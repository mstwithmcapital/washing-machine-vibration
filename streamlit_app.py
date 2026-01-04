import streamlit as st
from pathlib import Path
import tempfile
import os
import numpy as np

from analysis import (
    load_audio,
    fft_analysis,
    make_time_spectrum_fig,
    make_time_domain_fig,
    make_frequency_fig,
    make_spectrogram_fig,
    estimate_rpm,
    rms,
    summarize_peaks,
)

import pandas as pd


st.set_page_config(page_title="Washing Machine Vibration Analyzer", layout='wide')

# Simple dark-mode CSS
st.markdown(
    """
    <style>
    .reportview-container {background-color: #0e0f12; color: #d6d6d6}
    .sidebar .sidebar-content {background-color: #0b0c0f}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Washing Machine Vibration Analyzer (Dark)")
st.markdown("Upload two audio files (e.g. without/with object) and the app will compare their spectra, estimate motor RPM, show spectrograms and summary metrics.")

col1, col2 = st.columns([1, 3])

with col1:
    st.header("Inputs")
    f1 = st.file_uploader("Audio 1 (without)", type=['wav', 'm4a', 'mp3', 'flac'])
    f2 = st.file_uploader("Audio 2 (with)", type=['wav', 'm4a', 'mp3', 'flac'])
    start = st.number_input('Trim start (s)', value=0.0)
    end = st.number_input('Trim end (s)', value=20.0)
    maxf = st.number_input('Max freq to plot (Hz)', value=500.0)
    run = st.button('Run analysis')

def _save_uploaded(uploader, name):
    """Save uploaded file to a temporary file and return its Path.

    The file will be removed by the caller after processing to avoid leaving
    persistent files on disk.
    """
    if uploader is None:
        return None
    tf = tempfile.NamedTemporaryFile(prefix=name + '_', delete=False, suffix=Path(uploader.name).suffix)
    try:
        tf.write(uploader.read())
        tf.flush()
        return Path(tf.name)
    finally:
        tf.close()

if run:
    if f1 is None or f2 is None:
        st.error('Please upload both audio files to compare.')
    else:
        p1 = _save_uploaded(f1, 'input1')
        p2 = _save_uploaded(f2, 'input2')

        # Ensure temporary files are removed after analysis
        try:
            y1, sr1, used1 = load_audio(p1, sr=None, outdir=Path(tempfile.gettempdir()))
            y2, sr2, used2 = load_audio(p2, sr=None, outdir=Path(tempfile.gettempdir()))

            # trim
            s_i = int(max(0, start) * sr1)
            e_i = int(min(len(y1), end * sr1)) if end > 0 else len(y1)
            y1 = y1[s_i:e_i]
            s_i2 = int(max(0, start) * sr2)
            e_i2 = int(min(len(y2), end * sr2)) if end > 0 else len(y2)
            y2 = y2[s_i2:e_i2]

            # Create side-by-side visuals
            st.header('Time-domain and Frequency Comparison')
            c_time = st.columns(2)
            # Time domain figs
            fig_t1 = make_time_domain_fig(y1, sr1, title='Audio 1 — Time Domain')
            fig_t2 = make_time_domain_fig(y2, sr2, title='Audio 2 — Time Domain')
            with c_time[0]:
                st.pyplot(fig_t1)
            with c_time[1]:
                st.pyplot(fig_t2)

            # Frequency spectra side-by-side
            c_freq = st.columns(2)
            fig_f1 = make_frequency_fig(y1, sr1, max_freq=maxf, title='Audio 1 — Frequency Spectrum')
            fig_f2 = make_frequency_fig(y2, sr2, max_freq=maxf, title='Audio 2 — Frequency Spectrum')
            with c_freq[0]:
                st.pyplot(fig_f1)
            with c_freq[1]:
                st.pyplot(fig_f2)

            # Spectrograms side-by-side
            st.header('Spectrograms')
            c_sp = st.columns(2)
            fig_sp1 = make_spectrogram_fig(y1, sr1, max_freq=maxf)
            fig_sp2 = make_spectrogram_fig(y2, sr2, max_freq=maxf)
            with c_sp[0]:
                st.subheader('Audio 1')
                st.pyplot(fig_sp1)
            with c_sp[1]:
                st.subheader('Audio 2')
                st.pyplot(fig_sp2)

            # Compute FFT & peaks
            f1a, m1a = fft_analysis(y1, sr1)
            f2a, m2a = fft_analysis(y2, sr2)

            # RPM estimation
            f0_1, rpm1 = estimate_rpm(f1a, m1a)
            f0_2, rpm2 = estimate_rpm(f2a, m2a)

            # Summary metrics side-by-side
            st.header('Summary Metrics')
            metrics_cols = st.columns(2)
            metrics_df = pd.DataFrame([
                {'metric': 'core_freq_hz', 'audio1': float(f1a[np.argmax(m1a)]), 'audio2': float(f2a[np.argmax(m2a)])},
                {'metric': 'est_f0_hz', 'audio1': f0_1, 'audio2': f0_2},
                {'metric': 'est_rpm', 'audio1': rpm1, 'audio2': rpm2},
                {'metric': 'rms', 'audio1': rms(y1), 'audio2': rms(y2)}
            ])
            st.table(metrics_df)

            # Peaks side-by-side
            st.header('Top Peaks (within plotting range)')
            pk1 = summarize_peaks(f1a, m1a, top_n=8, max_freq=maxf)
            pk2 = summarize_peaks(f2a, m2a, top_n=8, max_freq=maxf)
            cpk = st.columns(2)
            with cpk[0]:
                st.subheader('Audio 1 Peaks')
                st.table(pk1)
            with cpk[1]:
                st.subheader('Audio 2 Peaks')
                st.table(pk2)

            # Conclusion
            st.header('Conclusion')
            if rpm1 is not None and rpm2 is not None:
                st.write(f'Estimated motor RPM — Audio1: {rpm1:.1f} RPM; Audio2: {rpm2:.1f} RPM')
            if rms(y2) > rms(y1):
                st.write('Audio 2 shows higher RMS vibration energy — likely more vibration after the change.')
            else:
                st.write('Audio 2 does not show higher RMS energy than Audio 1.')

            st.markdown('Download metrics:')
            csv = metrics_df.to_csv(index=False).encode('utf-8')
            st.download_button('Download metrics.csv', data=csv, file_name='metrics.csv', mime='text/csv')
        finally:
            try:
                if p1 is not None and p1.exists():
                    os.unlink(p1)
            except Exception:
                pass
            try:
                if p2 is not None and p2.exists():
                    os.unlink(p2)
            except Exception:
                pass
        
