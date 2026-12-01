VeriStamp demo: how to run it on a Mac
======================================

What is in this folder
  app.py              the demo page (Gradio)
  smoke_test.py       a quick check that all models load and the pipeline runs
  requirements.txt    the Python packages
  m3_watermark.py, detectors.py, veristamp_pipeline.py    the project code, unchanged
  models/             the model files (M3, M1, M2, Late Fusion thresholds), about 130 MB
  examples/           five example photos (the last one already carries a stamp)

One-time setup (5 to 15 minutes, needs internet)
  0. Check your Python. You need 3.10 or newer, and it must be the native Apple Silicon (arm64) version:
         python3 --version
         python3 -c "import platform; print(platform.machine())"
     The second command must print arm64. If the version is 3.9 or older (the Python that ships with
     macOS), install a newer one: download the macOS installer for Python 3.12 from python.org, or run
     "brew install python@3.12". Then use python3.12 instead of python3 in the steps below.
     An M1 MacBook Air is fine for this demo, with 8 GB of memory or more.
  1. Open Terminal and go into this folder:
         cd path/to/VeriStamp_demo
  2. Create and activate a clean environment:
         python3 -m venv .venv
         source .venv/bin/activate
  3. Install the packages:
         pip install --upgrade pip
         pip install -r requirements.txt

Check that everything works (the first run downloads the CLIP model, about 600 MB)
         python smoke_test.py
  It should end with "ALL OK". If a step says FAILED, copy the message and ask for help.

Start the demo
         python app.py
  A page opens in your browser at http://127.0.0.1:7860. It runs only on this computer.
  Press Ctrl+C in Terminal to stop it.

Before the presentation
  - Run python smoke_test.py and python app.py once, with internet, so CLIP is downloaded.
  - Run one photo before you start, because the first photo is slower.
  - Keep a short screen recording of the demo as a backup.

Using the demo
  1. Pick an example photo (or upload your own) and click "Run VeriStamp".
  2. The returned photo carries the stamp. Download it as a PNG if you want to keep the stamp exactly.
  3. Choose an edit and click "Apply edit and check again".

Wording: a "valid stamp" only says which verdict the detectors gave when the photo was stamped.
It is not signed, so never call it "verified" or "authentic".

If the detectors do not load, the page still works: photos without a stamp get the verdict you choose.
If you move the models, set the folder with:   VERISTAMP_MODELS=/path/to/models python app.py
