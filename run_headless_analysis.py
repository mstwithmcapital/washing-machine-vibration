from pathlib import Path
from analysis import load_audio, fft_analysis, make_time_spectrum_fig, make_spectrogram_fig, estimate_rpm, rms, summarize_peaks
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path('webapp_output')
OUT.mkdir(exist_ok=True)

def save_fig(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    a_dir = Path('..') / 'sound'
    p1 = a_dir / 'Without bottle.m4a'
    p2 = a_dir / 'With bottle.m4a'

    y1, sr1, used1 = load_audio(p1, sr=None, outdir=OUT)
    y2, sr2, used2 = load_audio(p2, sr=None, outdir=OUT)

    # Trim first 20s if longer
    y1 = y1[:sr1*20]
    y2 = y2[:sr2*20]

    # Save time/freq fig
    fig = make_time_spectrum_fig(y1, sr1, y2, sr2, max_freq=500.0)
    save_fig(fig, 'time_spectrum_compare.png')

    # Spectrogram for with
    fig2 = make_spectrogram_fig(y2, sr2, max_freq=500.0)
    save_fig(fig2, 'spectrogram_with.png')

    # FFT and peaks
    f1, m1 = fft_analysis(y1, sr1)
    f2, m2 = fft_analysis(y2, sr2)

    # RPM
    f0_1, rpm1 = estimate_rpm(f1, m1)
    f0_2, rpm2 = estimate_rpm(f2, m2)

    metrics = {
        'core_freq_without_hz': float(f1[m1.argmax()]),
        'core_freq_with_hz': float(f2[m2.argmax()]),
        'est_f0_without_hz': f0_1,
        'est_rpm_without': rpm1,
        'est_f0_with_hz': f0_2,
        'est_rpm_with': rpm2,
        'rms_without': rms(y1),
        'rms_with': rms(y2)
    }

    pd.DataFrame([metrics]).to_csv(OUT / 'metrics.csv', index=False)

    pk1 = summarize_peaks(f1, m1, top_n=8, max_freq=500.0)
    pk2 = summarize_peaks(f2, m2, top_n=8, max_freq=500.0)
    pk1.to_csv(OUT / 'peaks_without.csv', index=False)
    pk2.to_csv(OUT / 'peaks_with.csv', index=False)

    print('Saved outputs to', OUT.resolve())
    print(metrics)


if __name__ == '__main__':
    main()
