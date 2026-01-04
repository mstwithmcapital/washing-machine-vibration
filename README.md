Washing Machine Vibration — Audio Analysis

What this does
- Compares two audio recordings (without and with a bottle placed on the washing machine).
- Computes FFT, dominant frequencies, top peaks, RMS vibration energy, difference spectrum, spectrogram and envelope.
- Saves plots and CSV outputs to an output directory.

Requirements
- Python 3.8+
- System: ffmpeg installed and on PATH (required for decoding m4a via audioread).
- Python packages: see `requirements.txt`.

Install
Open PowerShell and run:

```powershell
python -m pip install -r requirements.txt
# ensure ffmpeg is installed. On Windows, download from ffmpeg.org and add to PATH.
```

Usage

```powershell
# from the project code directory
python main.py --without "..\sound\Without bottle.m4a" --with "..\sound\With bottle.m4a" --start 0 --end 20 --max-freq 500 --outdir analysis_output
```

Outputs
- `analysis_output/metrics.csv` — summary metrics (core frequencies, RMS, resonance, etc.)
- `analysis_output/peaks.csv` — list of top peaks in each recording
- PNG images: `time_domain.png`, `frequency_spectrum.png`, `difference_spectrum.png`, `spectrogram_with_bottle.png`, `envelope_with_bottle.png`

Interpretation tips
- core_f_*: the dominant frequency in the analysed segment. Multiply by 60 to get RPM.
- peaks.csv: shows the most energetic frequency components within the plotting range.
- resonance_hz: the frequency with the largest increase when the bottle is present — likely a bottle-coupled resonance.
- RMS increase: a simple scalar measure of vibration energy change.

Next steps / improvements you can add
- Windowed (moving) spectral analysis to detect time-varying resonances.
- Automatically detect steady-state region instead of fixed `--start/--end`.
- Use band energy ratios for low/medium/high bands to quantify tonal vs broadband changes.
- Add automated event detection (impacts, rattles) using envelope thresholding.

Deployment (free hosting options)
--------------------------------
You can deploy the Streamlit app for free. Two easy options:

1) Streamlit Community Cloud (recommended)
 - Push your project to a public GitHub repository.
 - Ensure `app.py` or `streamlit_app.py` exists at the repo root (this repo includes `code/app.py`).
 - Ensure `requirements.txt` lists all Python dependencies (already included).
 - Go to https://share.streamlit.io, sign in with GitHub and select the repo and branch. Streamlit Cloud will deploy automatically.

Notes for Streamlit Cloud:
 - Public repositories are supported for free. Private repos may require a paid plan.
 - The platform runs `streamlit run app.py` by default. We added `app.py` as an entrypoint.
 - If your app needs ffmpeg for decoding M4A, include `imageio-ffmpeg` in `requirements.txt` (already present). The bundled ffmpeg from `imageio-ffmpeg` will usually work without system `ffmpeg`.

2) Hugging Face Spaces (Streamlit runtime)
 - Create a new Space at https://huggingface.co/spaces and choose Streamlit.
 - Push your repo files (including `app.py`, `requirements.txt`, and optionally `apt.txt`).
 - If you need system packages like `ffmpeg`, add `apt.txt` containing `ffmpeg` (this repo includes `code/apt.txt`).

Commands to push your code to GitHub (PowerShell)
1) Create a new GitHub repository (on github.com) named e.g. `washing-machine-vibration`.
2) Push the `code` folder as the repo root (do this from the `code` directory):

```powershell
cd 'e:\work\Python Projects\Washing Machine Vibration\code'
git init
git add .
git commit -m "Initial commit - washing machine vibration analyzer"
git branch -M main
git remote add origin https://github.com/<your-username>/washing-machine-vibration.git
git push -u origin main
```

After pushing, connect the repo in Streamlit Cloud (share.streamlit.io) or create a Space in Hugging Face and select the repo.

Troubleshooting
- If audio decoding fails on the host, ensure `imageio-ffmpeg` is in `requirements.txt` or include `ffmpeg` via `apt.txt` (for Hugging Face Spaces). Streamlit Cloud generally does not allow `apt.txt` but `imageio-ffmpeg` often suffices.
- Check the web host logs (Streamlit Cloud / Spaces) for errors and add missing dependencies.

If you want, I can:
- Prepare the repo for deployment (move files to repo root, create a small `README_deploy.md`, and verify `requirements.txt`).
- Walk you step-by-step while you push to GitHub and deploy on Streamlit Cloud or Hugging Face Spaces.

If you'd like, I can:
- run a quick local validation (if you provide sample audio files in the workspace), or
- add a Jupyter notebook with interactive plots and explanations.
