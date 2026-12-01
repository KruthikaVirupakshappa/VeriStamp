"""VeriStamp demo: read a stamp, detect, stamp, edit the photo, check it again.

    python app.py

The page opens in your browser at http://127.0.0.1:7860 and runs on this computer only.
Models are read from the folder ./models (or the folder in the VERISTAMP_MODELS variable):

    models/m3/best.pt                                  M3 watermark (final model, epoch 97)
    models/m1/best.pt, models/m1/vslib_m1_final/       M1 detector
    models/m2/best.pt, models/m2/thresholds.json       M2 detector
    models/fusion/late_thresholds.json                 Late Fusion thresholds

Wording rule for this demo: a stamp is "valid" when its checksum passes, and it only records which
verdict the detectors gave when the photo was stamped. It is not signed, so it is never proof that a
photo is authentic.
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageEnhance, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = Path(os.environ.get('VERISTAMP_MODELS', HERE / 'models'))

import m3_watermark as mw                                              # noqa: E402
from detectors import DetectorSet, M1Detector, M2Detector, late_fusion  # noqa: E402
from veristamp_pipeline import VeriStampPipeline, image_tag_for, to_verdict  # noqa: E402


# ================================================================ 1. Models
def load_models():
    m3 = mw.load_m3(MODELS / 'm3' / 'best.pt')
    detector_set, t_low, t_high, note = None, 0.35, 0.65, ''
    try:
        m1 = M1Detector(MODELS / 'm1' / 'vslib_m1_final', MODELS / 'm1' / 'best.pt')
        m2 = M2Detector(MODELS / 'm2' / 'best.pt')
        detector_set = DetectorSet({'m1_resnet': m1, 'm2_clip': m2}, fusion=late_fusion)
        thresholds = json.loads((MODELS / 'fusion' / 'late_thresholds.json').read_text())
        t_low, t_high = float(thresholds['t_low']), float(thresholds['t_high'])
    except Exception as error:                                          # the demo still works without them
        note = f'The detectors are switched off ({type(error).__name__}: {error}).'
        print('WARNING:', note, flush=True)
    return m3, detector_set, t_low, t_high, note


M3, DETECTORS, T_LOW, T_HIGH, DETECTOR_NOTE = load_models()
PIPELINE = (VeriStampPipeline(mw, M3, DETECTORS, decide_with='fusion', t_low=T_LOW, t_high=T_HIGH)
            if DETECTORS is not None else None)
MANUAL_P_AI = {'Real': 0.1, 'Uncertain': 0.5, 'AI': 0.9}


# ================================================================ 2. Edits (a subset of the ones in the report)
def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


def _jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


def _screenshot(image):
    """Resize to 80%, blur 0.5, small brightness and contrast change, resize back, save as PNG."""
    width, height = image.size
    small = image.resize((max(1, round(width * 0.8)), max(1, round(height * 0.8))), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(0.5))
    small = ImageEnhance.Contrast(ImageEnhance.Brightness(small).enhance(1.03)).enhance(0.97)
    return _png(small.resize((width, height), Image.BILINEAR))


# From mild to harsh. Each edit is shown with the result of our report (500 COCO test photos, full size):
# (share of stamps that stayed valid, share of bits read correctly). Source: Table 6 of the report.
EDITS = {
    'No edit (saved as PNG)': (_png, 96.0, 99.85),
    'Screenshot simulation': (_screenshot, 94.2, 99.71),
    'JPEG quality 70': (lambda im: _jpeg(im, 70), 90.0, 99.58),
    'JPEG quality 50': (lambda im: _jpeg(im, 50), 72.4, 98.75),
}


# ================================================================ 3. Small helpers
def image_id_for(image):
    return hashlib.sha1(image.tobytes()).hexdigest()[:16]


def scores_table(scores):
    return ('| Detector | P(AI) |\n|---|---|\n'
            f"| M1 (frequency ResNet-50) | **{scores['m1_resnet']:.3f}** |\n"
            f"| M2 (CLIP) | **{scores['m2_clip']:.3f}** |\n"
            f"| Late Fusion (average of M1 and M2) | **{scores['fusion']:.3f}** |\n")


# ================================================================ 4. Step 2: read the stamp, or detect and stamp
def process(photo, manual_verdict):
    if photo is None:
        raise gr.Error('Upload a photo or pick an example first.')
    photo = photo.convert('RGB')
    image_id = image_id_for(photo)
    warning = ''
    if min(photo.size) < 224:
        if PIPELINE is not None and not mw.extract(M3, photo)['valid']:
            width, height = photo.size
            message = (f'### This photo is too small\nIt is {width} x {height} pixels. The detectors need photos of at '
                       f'least **224 x 224 pixels**, so VeriStamp cannot score this one. Please use a larger photo. '
                       f'(A small photo that already carries a valid stamp can still be read.)')
            return None, message, None
        warning = ('\n\n*This photo is shorter than 224 px on one side. The detectors were built for larger '
                   'photos, so treat the scores with care.*')

    if PIPELINE is not None:
        out = PIPELINE.run(photo, image_id)
    else:                                                               # detectors off: stamp a chosen verdict
        read = mw.extract(M3, photo)
        if read['valid']:
            out = {'source': 'stamp', 'verdict': read['verdict'], 'p_ai': read['p_ai'], 'scores': None,
                   'detector_id': read['detector_id'], 'image_tag': read['image_tag'], 'photo': photo,
                   'seconds': 0.0}
        else:
            p_ai, tag = MANUAL_P_AI[manual_verdict], image_tag_for(image_id)
            out = {'source': 'detectors', 'verdict': manual_verdict, 'p_ai': p_ai, 'scores': None,
                   'detector_id': 0, 'image_tag': tag,
                   'photo': mw.embed(M3, photo, manual_verdict, p_ai, detector_id=0, image_tag=tag),
                   'seconds': 0.0}

    if out['source'] == 'stamp':
        expected = mw.read_bits(M3, out['photo'])
        report = (f"### Valid stamp found. Stored verdict: **{out['verdict']}**\n"
                  f"The checksum passed, so the detectors were **skipped**. The stamp stores P(AI) about "
                  f"{out['p_ai']:.2f}, detector id {out['detector_id']} and image tag {out['image_tag']}.\n\n"
                  f"*This only records what the detectors said when the photo was stamped. The stamp is not "
                  f"signed, so it does not prove the photo is authentic.*{warning}")
    else:
        expected = mw.encode_payload(out['verdict'], out['p_ai'], detector_id=out['detector_id'],
                                     image_tag=out['image_tag'])
        if out['scores'] is not None:
            detail = (f"No valid stamp was found, so the detectors ran.\n\n{scores_table(out['scores'])}\n"
                      f"With Late Fusion's thresholds ({T_LOW:.3f} and {T_HIGH:.3f}) the verdict is "
                      f"**{out['verdict']}**.")
        else:
            detail = (f"No valid stamp was found and the detectors are off, so the verdict you chose "
                      f"(**{out['verdict']}**) was stamped.")
        report = (f"### Verdict: **{out['verdict']}**\n{detail}\n\nThe verdict is now hidden in the returned "
                  f"photo as a 32-bit stamp ({out['seconds']:.1f} s). Download the PNG to keep it exactly.{warning}")
    return out['photo'], report, (out['photo'], expected, image_id)


# ================================================================ 5. Step 3: edit the returned photo, check again
def apply_edit(state, edit_name):
    if state is None:
        raise gr.Error('Run VeriStamp on a photo first (step 2).')
    stamped, expected, image_id = state
    edit, valid_rate, bit_rate = EDITS[edit_name]
    edited = edit(stamped)
    read = mw.extract(M3, edited)
    bits_ok = sum(a == b for a, b in zip(read['bits'], expected))
    line = f'Bits read correctly after this edit: **{bits_ok} of 32** ({bits_ok / 32:.0%}). '
    if read['valid']:
        report = (f"### Valid stamp. Stored verdict: **{read['verdict']}**\n{line}The checksum passed, so the "
                  f"answer comes from the stamp and the detectors are not needed.")
    else:
        report = (f"### No valid stamp after this edit\n{line}The checksum failed, so the stored verdict "
                  f"cannot be used.")
        if DETECTORS is not None:
            scores = DETECTORS(edited, image_id)
            report += (f"\n\nThe detectors run again:\n\n{scores_table(scores)}\nThe verdict is "
                       f"**{to_verdict(scores['fusion'], T_LOW, T_HIGH)}**.")
        report += ('\n\n*A missing stamp is only a signal for a photo that was stamped. It does not prove that the '
                   'photo was edited by AI, because strong JPEG compression breaks stamps too.*')
    report += (f"\n\n**In our report** (500 test photos, this edit): **{valid_rate}%** of stamps stayed valid and "
               f"**{bit_rate}%** of bits were read correctly.")
    return edited, report


# ================================================================ 6. The page
INTRO = """# VeriStamp demo
**Idea:** hide the detector's verdict inside the photo, so it stays with the photo.
VeriStamp first looks for a hidden **32-bit stamp**. A valid stamp gives the stored verdict. Without one,
**M1 and M2** score the photo, **Late Fusion** combines them, and **M3** hides the verdict in the photo.
A valid stamp is a record of what the detectors said. It is **not proof of authenticity**."""

LIMITS = """**What the stamp can and cannot do**
- It is **not signed**: anyone with the model could write a false verdict.
- It survives a screenshot and moderate JPEG compression, but **not AI regeneration** (only 13.6% of stamps stayed
  valid after a Stable Diffusion VAE round trip) and not cropping.
- It is slightly **visible** near the photo's border in some photos.
- The detectors **miss some AI photos**, especially Stable Diffusion, which they never saw in training: in our pipeline
  test, 22.5% of AI photos were stamped as Real.
- A missing stamp only means something for a photo that was stamped."""

CAPTIONS = {
    'example_ai_adm': 'AI photo (ADM)',
    'example_ai_stable_diffusion': 'AI photo (Stable Diffusion)',
    'example_real_a': 'Real photo A',
    'example_real_b': 'Real photo B',
    'example_stamped_by_m3': 'Already stamped',
}
example_files = sorted(p for p in (HERE / 'examples').glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
pipeline_picture = HERE / 'assets' / 'pipeline.png'

with gr.Blocks(title='VeriStamp demo') as demo:
    gr.Markdown(INTRO)
    if DETECTOR_NOTE:
        gr.Markdown(f'**{DETECTOR_NOTE}** Photos without a stamp get the verdict you choose below.')
    state = gr.State()

    gr.Markdown('## Step 1: choose a photo')
    with gr.Row():
        with gr.Column():
            photo_in = gr.Image(type='pil', format='png', label='Photo (upload, or click an example below)', height=340)
            manual = gr.Radio(list(MANUAL_P_AI), value='AI', label='Verdict to stamp (only used if the detectors are off)',
                              visible=PIPELINE is None)
            if example_files:
                gr.Examples(examples=[[str(p)] for p in example_files], inputs=[photo_in], cache_examples=False,
                            example_labels=[CAPTIONS.get(p.stem, p.stem) for p in example_files],
                            label='Example photos')

    gr.Markdown('## Step 2: run VeriStamp')
    run_button = gr.Button('Run VeriStamp', variant='primary')
    with gr.Row():
        report_out = gr.Markdown()
        photo_out = gr.Image(type='pil', format='png', label='Photo returned by VeriStamp (PNG, carries the stamp)',
                             interactive=False, height=340)

    gr.Markdown('## Step 3: edit the returned photo and check it again')
    with gr.Row():
        edit_choice = gr.Dropdown(list(EDITS), value='Screenshot simulation',
                                  label='Edit (from mild to harsh)')
        edit_button = gr.Button('Apply edit and check again')
    with gr.Row():
        edit_report = gr.Markdown()
        edited_out = gr.Image(type='pil', format='png', label='Edited photo', interactive=False, height=300)

    with gr.Accordion('How it works, and what it cannot do', open=False):
        if pipeline_picture.exists():
            gr.Image(value=str(pipeline_picture), show_label=False, interactive=False, height=260)
        gr.Markdown(LIMITS)

    run_button.click(process, inputs=[photo_in, manual], outputs=[photo_out, report_out, state]).then(
        lambda: (None, ''), inputs=None, outputs=[edited_out, edit_report])   # old edit result no longer applies
    edit_button.click(apply_edit, inputs=[state, edit_choice], outputs=[edited_out, edit_report])

if __name__ == '__main__':
    # Normal use: runs on this computer only. For a short test with teammates, start it with
    #     VERISTAMP_SHARE=1 python app.py
    # and Gradio prints a temporary public link (valid for about a week, only while this app keeps running).
    share = os.environ.get('VERISTAMP_SHARE') == '1'
    demo.launch(server_name='127.0.0.1', server_port=7860, inbrowser=not share, share=share)
