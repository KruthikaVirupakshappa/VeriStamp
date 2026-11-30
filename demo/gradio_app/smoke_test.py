"""Quick check that every model loads and the pipeline runs. Run this BEFORE the demo:

    python smoke_test.py

It prints OK or FAILED for each step. Nothing is written to disk.
"""
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = Path(os.environ.get('VERISTAMP_MODELS', HERE / 'models'))
failed = []


def step(name, fn, describe=None):
    """Run fn, print OK or FAILED, and return its result (None if it failed)."""
    start = time.time()
    try:
        result = fn()
        extra = f': {describe(result)}' if describe else ''
        print(f'OK      {name} ({time.time() - start:.1f} s){extra}', flush=True)
        return result
    except Exception as error:
        failed.append(name)
        print(f'FAILED  {name}: {type(error).__name__}: {error}', flush=True)
        return None


photo_path = next(iter(sorted((HERE / 'examples').glob('example_real_a*'))), None)
photo = Image.open(photo_path).convert('RGB') if photo_path else Image.new('RGB', (320, 320), (120, 140, 160))

import m3_watermark as mw                                              # noqa: E402
from detectors import DetectorSet, M1Detector, M2Detector, late_fusion  # noqa: E402

m3 = step('load M3', lambda: mw.load_m3(MODELS / 'm3' / 'best.pt'), lambda m: f'epoch {m.epoch}')


def stamp_and_read():
    stamped = mw.embed(m3, photo, 'AI', 0.9, image_tag=123)
    result = mw.extract(m3, stamped)
    assert result['valid'] and result['verdict'] == 'AI', result
    return result


if m3:
    step('M3 stamp and read back', stamp_and_read, lambda r: f"verdict {r['verdict']}, valid {r['valid']}")

m1 = step('load M1', lambda: M1Detector(MODELS / 'm1' / 'vslib_m1_final', MODELS / 'm1' / 'best.pt'))
m2 = step('load M2 (downloads CLIP the first time)', lambda: M2Detector(MODELS / 'm2' / 'best.pt'))
thresholds = step('Late Fusion thresholds', lambda: json.loads((MODELS / 'fusion' / 'late_thresholds.json').read_text()),
                  lambda t: f"{t['t_low']:.3f} and {t['t_high']:.3f}")

if m1 and m2 and m3 and thresholds:
    from veristamp_pipeline import VeriStampPipeline
    pipeline = VeriStampPipeline(mw, m3, DetectorSet({'m1_resnet': m1, 'm2_clip': m2}, fusion=late_fusion),
                                 decide_with='fusion', t_low=float(thresholds['t_low']),
                                 t_high=float(thresholds['t_high']))

    def run_pipeline():
        first = pipeline.run(photo, 'smoke-test')
        again = pipeline.run(first['photo'], 'smoke-test')
        assert first['source'] == 'detectors' and again['source'] == 'stamp', (first['source'], again['source'])
        return first, again

    step('full pipeline (detect, stamp, read again)', run_pipeline,
         lambda r: f"first pass {r[0]['verdict']} in {r[0]['seconds']:.1f} s, second pass answered from the stamp")

print()
print('ALL OK. You can start the demo with: python app.py' if not failed else f'FAILED STEPS: {failed}')
sys.exit(1 if failed else 0)
