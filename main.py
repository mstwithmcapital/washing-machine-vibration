import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import hilbert, find_peaks
import subprocess

# Optional: use imageio-ffmpeg as a bundled ffmpeg fallback when system ffmpeg isn't installed
try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None


def parse_args():
    p = argparse.ArgumentParser(description="Compare vibration spectra of two recordings (without/with bottle)")
    p.add_argument("--without", required=True, help="Path to recording without bottle (m4a/wav)")
    p.add_argument("--with", required=True, dest="with_b", help="Path to recording with bottle (m4a/wav)")
    p.add_argument("--start", type=float, default=0.0, help="Trim start (sec)")
    p.add_argument("--end", type=float, default=20.0, help="Trim end (sec)")
    p.add_argument("--max-freq", type=float, default=500.0, help="Max frequency to show (Hz)")
    p.add_argument("--outdir", default="analysis_output", help="Directory to save plots and CSV")
    return p.parse_args()


def ensure_outdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def clamp_signal(signal, sr, start, end):
    start_i = int(start * sr)
    end_i = int(end * sr) if end is not None and end > 0 else len(signal)
    return signal[start_i:end_i]


def fft_analysis(signal, sr):
    fft = np.fft.rfft(signal)
    freq = np.fft.rfftfreq(len(signal), 1 / sr)
    mag = np.abs(fft)
    return freq, mag


def dominant_frequency(freq, mag):
    return float(freq[np.argmax(mag)])


def find_top_peaks(freq, mag, top_n=6, min_freq=1.0, max_freq=1000.0):
    mask = (freq >= min_freq) & (freq <= max_freq)
    mags = mag.copy()
    mags[~mask] = 0
    # use simple sorting to pick top peaks
    idx = np.argsort(mags)[-top_n:][::-1]
    peaks = [(float(freq[i]), float(mag[i])) for i in idx if mags[i] > 0]
    return peaks


# ==========================
# Main
# ==========================
def main():
    args = parse_args()
    FILE_WITHOUT_BOTTLE = Path(args.without)
    FILE_WITH_BOTTLE = Path(args.with_b)
    TRIM_START_SEC = args.start
    TRIM_END_SEC = args.end
    MAX_FREQ_PLOT = args.max_freq
    OUTDIR = Path(args.outdir)

    ensure_outdir(OUTDIR)

    # If system ffmpeg isn't available for audioread, try to prepend imageio-ffmpeg's binary
    if imageio_ffmpeg is not None:
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_dir = str(Path(ffmpeg_exe).parent)
            # Prepend to PATH so audioread can find it
            os.environ['PATH'] = ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
        except Exception:
            # ignore and continue; librosa will try other backends
            pass

    def convert_to_wav(input_path: Path, out_path: Path):
        """Convert input audio to WAV using ffmpeg binary (imageio-ffmpeg or system ffmpeg)."""
        ffmpeg_exe_local = None
        if imageio_ffmpeg is not None:
            try:
                ffmpeg_exe_local = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_exe_local = None

        if ffmpeg_exe_local is None:
            ffmpeg_exe_local = "ffmpeg"  # rely on system ffmpeg

        cmd = [ffmpeg_exe_local, '-y', '-i', str(input_path), str(out_path)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return out_path
        except Exception:
            # conversion failed
            return None
    # ==========================
    # LOAD AUDIO (convert M4A -> WAV first if needed)
    # ==========================
    def prepare_path(p: Path, label: str):
        if p.suffix.lower() in ['.wav', '.flac', '.aiff', '.aif']:
            return p
        # convert to wav in OUTDIR
        out_wav = OUTDIR / f"{label}.wav"
        conv = convert_to_wav(p, out_wav)
        if conv is None or not conv.exists():
            raise RuntimeError(f"Failed to convert {p} to WAV; install ffmpeg or check file.")
        return conv

    p1 = prepare_path(FILE_WITHOUT_BOTTLE, 'without')
    p2 = prepare_path(FILE_WITH_BOTTLE, 'with')

    y1, sr1 = librosa.load(str(p1), sr=None)
    y2, sr2 = librosa.load(str(p2), sr=None)

    if sr1 != sr2:
        # Resample second signal to match the first
        y2 = librosa.resample(y2, orig_sr=sr2, target_sr=sr1)
        sr2 = sr1

    sr = sr1

    # Trim signals
    y1 = clamp_signal(y1, sr, TRIM_START_SEC, TRIM_END_SEC)
    y2 = clamp_signal(y2, sr, TRIM_START_SEC, TRIM_END_SEC)

    # Time domain plot (saved)
    plt.figure(figsize=(12, 4))
    plt.plot(y1, label="Without Bottle", alpha=0.7)
    plt.plot(y2, label="With Bottle", alpha=0.7)
    plt.legend()
    plt.title("Time Domain Vibration Signal")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    tfile = OUTDIR / "time_domain.png"
    plt.savefig(tfile, dpi=150, bbox_inches='tight')
    plt.close()

    # FFT
    f1, m1 = fft_analysis(y1, sr)
    f2, m2 = fft_analysis(y2, sr)

    # Frequency spectrum (saved)
    plt.figure(figsize=(12, 5))
    plt.semilogy(f1, m1, label="Without Bottle")
    plt.semilogy(f2, m2, label="With Bottle")
    plt.xlim(0, MAX_FREQ_PLOT)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title("Frequency Spectrum Comparison")
    plt.legend()
    sf = OUTDIR / "frequency_spectrum.png"
    plt.savefig(sf, dpi=150, bbox_inches='tight')
    plt.close()

    # Dominant frequency
    core_f1 = dominant_frequency(f1, m1)
    core_f2 = dominant_frequency(f2, m2)

    print("\n=== CORE FREQUENCIES ===")
    print(f"Without Bottle: {core_f1:.2f} Hz  ({core_f1*60:.1f} RPM)")
    print(f"With Bottle   : {core_f2:.2f} Hz  ({core_f2*60:.1f} RPM)")

    print("\n=== TOP PEAKS (Without Bottle) ===")
    peaks1 = find_top_peaks(f1, m1, top_n=8, min_freq=1.0, max_freq=MAX_FREQ_PLOT)
    for fr, mg in peaks1:
        print(f"{fr:.2f} Hz (mag {mg:.1f})")

    print("\n=== TOP PEAKS (With Bottle) ===")
    peaks2 = find_top_peaks(f2, m2, top_n=8, min_freq=1.0, max_freq=MAX_FREQ_PLOT)
    for fr, mg in peaks2:
        print(f"{fr:.2f} Hz (mag {mg:.1f})")

    # Harmonics of core frequency (with bottle)
    print("\n=== HARMONICS (With Bottle) ===")
    for i in range(1, 6):
        print(f"H{i}: {i * core_f2:.2f} Hz")

    # Difference spectrum (saved)
    diff_mag = m2 - m1
    plt.figure(figsize=(12, 4))
    plt.plot(f1, diff_mag)
    plt.xlim(0, MAX_FREQ_PLOT)
    plt.title("Difference Spectrum (With − Without Bottle)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude Change")
    plt.axhline(0, color='gray', linestyle='--')
    dfp = OUTDIR / "difference_spectrum.png"
    plt.savefig(dfp, dpi=150, bbox_inches='tight')
    plt.close()

    # Resonance identification
    res_idx = int(np.argmax(diff_mag))
    res_freq = float(f1[res_idx])

    print("\n=== RESONANCE ===")
    print(f"Bottle-induced resonance frequency: {res_freq:.2f} Hz")

    # RMS vibration energy
    def rms(signal):
        return float(np.sqrt(np.mean(signal ** 2)))

    rms1 = rms(y1)
    rms2 = rms(y2)

    print("\n=== VIBRATION ENERGY ===")
    print(f"RMS Without Bottle: {rms1:.6f}")
    print(f"RMS With Bottle   : {rms2:.6f}")
    print(f"Increase Factor   : {rms2 / rms1:.2f}x")

    # Spectrogram (with bottle) saved
    S = np.abs(librosa.stft(y2))
    plt.figure(figsize=(12, 5))
    librosa.display.specshow(librosa.amplitude_to_db(S, ref=np.max), sr=sr, x_axis='time', y_axis='hz')
    plt.ylim(0, MAX_FREQ_PLOT)
    plt.colorbar(label="dB")
    plt.title("Spectrogram – With Bottle")
    spf = OUTDIR / "spectrogram_with_bottle.png"
    plt.savefig(spf, dpi=150, bbox_inches='tight')
    plt.close()

    # Envelope analysis
    envelope = np.abs(hilbert(y2))
    plt.figure(figsize=(12, 4))
    plt.plot(envelope)
    plt.title("Envelope Signal (Impact / Rattling Detection)")
    plt.xlabel("Samples")
    plt.ylabel("Envelope Amplitude")
    envf = OUTDIR / "envelope_with_bottle.png"
    plt.savefig(envf, dpi=150, bbox_inches='tight')
    plt.close()

    # Save metrics and peaks
    metrics = {
        "core_f_without_hz": core_f1,
        "core_f_with_hz": core_f2,
        "core_f_without_rpm": core_f1 * 60.0,
        "core_f_with_rpm": core_f2 * 60.0,
        "resonance_hz": res_freq,
        "rms_without": rms1,
        "rms_with": rms2,
        "rms_increase": rms2 / rms1,
        "sr": sr,
    }
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(OUTDIR / "metrics.csv", index=False)

    # Peaks
    peaks_rows = []
    for i, (fr, mg) in enumerate(peaks1, start=1):
        peaks_rows.append({"type": "without", "rank": i, "freq_hz": fr, "mag": mg})
    for i, (fr, mg) in enumerate(peaks2, start=1):
        peaks_rows.append({"type": "with", "rank": i, "freq_hz": fr, "mag": mg})
    pd.DataFrame(peaks_rows).to_csv(OUTDIR / "peaks.csv", index=False)

    print(f"\nSaved plots and CSV files to: {OUTDIR.resolve()}")
    print("\n=== ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
