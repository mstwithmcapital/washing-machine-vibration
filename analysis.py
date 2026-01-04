import os
import tempfile
import subprocess
from pathlib import Path
from typing import Tuple, List

import numpy as np
import librosa
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import hilbert

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None


def _ffmpeg_exe():
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return 'ffmpeg'
    return 'ffmpeg'


def convert_to_wav(in_path: Path, out_path: Path) -> bool:
    exe = _ffmpeg_exe()
    cmd = [exe, '-y', '-i', str(in_path), str(out_path)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path.exists()
    except Exception:
        return False


def load_audio(path: Path, sr=None, outdir: Path = None) -> Tuple[np.ndarray, int, Path]:
    """Load audio; if decoding fails, convert to WAV via ffmpeg and retry.

    Returns (y, sr, used_path)
    """
    path = Path(path)
    try:
        y, s = librosa.load(str(path), sr=sr)
        return y, s, path
    except Exception:
        # try convert
        if outdir is None:
            outdir = Path(tempfile.gettempdir())
        out_wav = Path(outdir) / (path.stem + '.wav')
        ok = convert_to_wav(path, out_wav)
        if not ok:
            raise
        y, s = librosa.load(str(out_wav), sr=sr)
        return y, s, out_wav


def fft_analysis(signal: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    fft = np.fft.rfft(signal)
    freq = np.fft.rfftfreq(len(signal), 1.0 / sr)
    mag = np.abs(fft)
    return freq, mag


def find_top_peaks(freq: np.ndarray, mag: np.ndarray, top_n: int = 6, min_freq=1.0, max_freq=1000.0):
    mask = (freq >= min_freq) & (freq <= max_freq)
    mags = mag.copy()
    mags[~mask] = 0
    idx = np.argsort(mags)[-top_n:][::-1]
    peaks = [(float(freq[i]), float(mag[i])) for i in idx if mags[i] > 0]
    return peaks


def estimate_rpm(freq: np.ndarray, mag: np.ndarray, search_min_hz=1.0, search_max_hz=30.0, max_harmonics=10):
    """Estimate motor rotational frequency (Hz) by searching for a low-frequency fundamental whose harmonics align with spectral peaks.

    Strategy:
    - Look for candidate fundamentals in [search_min_hz, search_max_hz]
    - For each candidate f0, compute a harmonic score: sum of magnitudes at integer multiples of f0 (within tolerance)
    - Return the candidate with highest harmonic score and its RPM (f0*60)
    """
    # Build a fast lookup by freq -> mag via interpolation
    mag_interp = lambda x: np.interp(x, freq, mag)

    candidates = np.linspace(search_min_hz, search_max_hz, 300)
    best = {'f0': None, 'score': -1}
    for f0 in candidates:
        score = 0.0
        for n in range(1, max_harmonics + 1):
            fn = f0 * n
            if fn > freq.max():
                break
            score += mag_interp(fn)
        if score > best['score']:
            best['score'] = float(score)
            best['f0'] = float(f0)

    if best['f0'] is None:
        return None, None
    return best['f0'], best['f0'] * 60.0


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal ** 2)))


def make_time_spectrum_fig(y1, sr1, y2, sr2, max_freq=500.0):
    f1, m1 = fft_analysis(y1, sr1)
    f2, m2 = fft_analysis(y2, sr2)

    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    ax[0].plot(y1, label='Without')
    ax[0].plot(y2, label='With', alpha=0.8)
    ax[0].legend()
    ax[0].set_title('Time Domain')

    ax[1].semilogy(f1, m1 + 1e-12, label='Without')
    ax[1].semilogy(f2, m2 + 1e-12, label='With')
    ax[1].set_xlim(0, max_freq)
    ax[1].set_xlabel('Frequency (Hz)')
    ax[1].set_ylabel('Magnitude')
    ax[1].legend()
    fig.tight_layout()
    return fig


def make_time_domain_fig(y, sr, title='Time Domain'):
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.plot(np.arange(len(y)) / float(sr), y)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    fig.tight_layout()
    return fig


def make_frequency_fig(y, sr, max_freq=500.0, title='Frequency Spectrum'):
    f, m = fft_analysis(y, sr)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.semilogy(f, m + 1e-12)
    ax.set_xlim(0, max_freq)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title(title)
    fig.tight_layout()
    return fig


def make_spectrogram_fig(y, sr, max_freq=500.0):
    S = np.abs(librosa.stft(y))
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(librosa.amplitude_to_db(S, ref=np.max), sr=sr, x_axis='time', y_axis='hz', ax=ax)
    ax.set_ylim(0, max_freq)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    return fig


def summarize_peaks(freq, mag, top_n=8, max_freq=500.0):
    peaks = find_top_peaks(freq, mag, top_n=top_n, min_freq=1.0, max_freq=max_freq)
    return pd.DataFrame([{'freq_hz': f, 'mag': m} for f, m in peaks])
