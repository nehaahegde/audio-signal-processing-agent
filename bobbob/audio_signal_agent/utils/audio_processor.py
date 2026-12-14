"""
Audio Feature Extraction Utilities
Processes audio files and extracts DSP features using librosa & scipy.
"""

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import io
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import signal as scipy_signal
import os
import tempfile


def load_audio(filepath: str, sr: int = 22050) -> tuple:
    """
    Load an audio file using librosa.

    Returns:
        (y, sr) - audio time series and sample rate
    """
    y, sr = librosa.load(filepath, sr=sr, mono=True)
    return y, sr


def extract_features(y: np.ndarray, sr: int) -> dict:
    """
    Extract comprehensive audio features from a signal.

    Args:
        y: Audio time series (numpy array)
        sr: Sample rate

    Returns:
        Dictionary of extracted features
    """
    features = {}

    # Basic temporal features
    features["duration_seconds"] = float(librosa.get_duration(y=y, sr=sr))
    features["sample_rate_hz"] = int(sr)
    features["total_samples"] = len(y)
    features["rms_energy"] = float(np.sqrt(np.mean(y**2)))
    features["zero_crossing_rate"] = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    # Spectral features
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features["spectral_centroid_mean_hz"] = float(np.mean(spectral_centroids))
    features["spectral_centroid_std_hz"] = float(np.std(spectral_centroids))

    spectral_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    features["spectral_bandwidth_mean_hz"] = float(np.mean(spectral_bw))

    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features["spectral_rolloff_mean_hz"] = float(np.mean(spectral_rolloff))

    spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
    features["spectral_flatness_mean"] = float(np.mean(spectral_flatness))

    # Chroma features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = float(np.mean(chroma))
    features["chroma_std"] = float(np.std(chroma))

    # MFCCs (first 13)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))

    # Tempo
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features["estimated_tempo_bpm"] = float(tempo)
    except Exception:
        features["estimated_tempo_bpm"] = 0.0

    # Harmonic / percussive split ratio
    try:
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        features["harmonic_ratio"] = float(np.mean(np.abs(y_harmonic)) / (np.mean(np.abs(y)) + 1e-8))
        features["percussive_ratio"] = float(np.mean(np.abs(y_percussive)) / (np.mean(np.abs(y)) + 1e-8))
    except Exception:
        pass

    # Loudness (approximate LUFS via RMS in dB)
    rms = librosa.feature.rms(y=y)[0]
    features["loudness_db"] = float(librosa.amplitude_to_db(np.mean(rms)))

    return features


def _fig_to_base64(fig) -> str:
    """Convert a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#1a1a2e")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_b64


def plot_waveform(y: np.ndarray, sr: int) -> str:
    """Generate waveform plot and return as base64 PNG."""
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    times = np.linspace(0, len(y) / sr, len(y))
    ax.plot(times, y, color="#00d4ff", linewidth=0.5, alpha=0.9)
    ax.set_xlabel("Time (s)", color="#e0e0e0")
    ax.set_ylabel("Amplitude", color="#e0e0e0")
    ax.set_title("Waveform", color="#ffffff", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_color("#333366")
    ax.grid(True, alpha=0.2, color="#333366")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_spectrogram(y: np.ndarray, sr: int) -> str:
    """Generate mel spectrogram plot and return as base64 PNG."""
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="plasma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="dB")
    ax.set_title("Mel Spectrogram", color="#ffffff", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#e0e0e0")
    ax.set_ylabel("Frequency (Hz)", color="#e0e0e0")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_color("#333366")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_mfcc(y: np.ndarray, sr: int) -> str:
    """Generate MFCC heatmap and return as base64 PNG."""
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    img = librosa.display.specshow(mfccs, sr=sr, x_axis="time", ax=ax, cmap="coolwarm")
    fig.colorbar(img, ax=ax, label="MFCC Coefficient")
    ax.set_title("MFCC (Mel-Frequency Cepstral Coefficients)", color="#ffffff", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#e0e0e0")
    ax.set_ylabel("MFCC Coefficients", color="#e0e0e0")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_color("#333366")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_spectral_features(y: np.ndarray, sr: int) -> str:
    """Plot spectral centroid, bandwidth, rolloff over time."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.patch.set_facecolor("#1a1a2e")

    times = librosa.times_like(librosa.feature.spectral_centroid(y=y, sr=sr)[0], sr=sr)

    spectral_items = [
        (librosa.feature.spectral_centroid(y=y, sr=sr)[0], "Spectral Centroid", "#00d4ff"),
        (librosa.feature.spectral_bandwidth(y=y, sr=sr)[0], "Spectral Bandwidth", "#ff6b6b"),
        (librosa.feature.spectral_rolloff(y=y, sr=sr)[0], "Spectral Rolloff (85%)", "#ffd93d"),
    ]

    for ax, (feat, name, color) in zip(axes, spectral_items):
        ax.set_facecolor("#16213e")
        ax.plot(times, feat, color=color, linewidth=1.0)
        ax.fill_between(times, feat, alpha=0.2, color=color)
        ax.set_ylabel(f"{name}\n(Hz)", color="#e0e0e0", fontsize=9)
        ax.tick_params(colors="#e0e0e0")
        ax.spines[:].set_color("#333366")
        ax.grid(True, alpha=0.15, color="#333366")

    axes[-1].set_xlabel("Time (s)", color="#e0e0e0")
    fig.suptitle("Spectral Features Over Time", color="#ffffff", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_chroma(y: np.ndarray, sr: int) -> str:
    """Generate chroma feature plot and return as base64 PNG."""
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    img = librosa.display.specshow(chroma, sr=sr, x_axis="time", y_axis="chroma", ax=ax, cmap="viridis")
    fig.colorbar(img, ax=ax, label="Intensity")
    ax.set_title("Chroma Feature Map", color="#ffffff", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#e0e0e0")
    ax.set_ylabel("Pitch Class", color="#e0e0e0")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_color("#333366")
    plt.tight_layout()
    return _fig_to_base64(fig)


def plot_fft_spectrum(y: np.ndarray, sr: int) -> str:
    """Plot FFT frequency spectrum."""
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    # Use a window of samples for FFT
    chunk = y[:n_fft] if len(y) >= n_fft else np.pad(y, (0, n_fft - len(y)))
    magnitude = np.abs(np.fft.rfft(chunk * np.hanning(n_fft)))
    magnitude_db = 20 * np.log10(magnitude + 1e-8)

    ax.plot(freqs, magnitude_db, color="#00d4ff", linewidth=1.0)
    ax.fill_between(freqs, magnitude_db, alpha=0.15, color="#00d4ff")
    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)", color="#e0e0e0")
    ax.set_ylabel("Magnitude (dB)", color="#e0e0e0")
    ax.set_title("FFT Frequency Spectrum", color="#ffffff", fontsize=14, fontweight="bold")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_color("#333366")
    ax.grid(True, alpha=0.2, color="#333366")
    ax.set_xlim([20, sr // 2])
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_all_plots(y: np.ndarray, sr: int) -> dict:
    """Generate all visualization plots."""
    plots = {}
    plots["waveform"] = plot_waveform(y, sr)
    plots["spectrogram"] = plot_spectrogram(y, sr)
    plots["mfcc"] = plot_mfcc(y, sr)
    plots["spectral_features"] = plot_spectral_features(y, sr)
    plots["chroma"] = plot_chroma(y, sr)
    plots["fft_spectrum"] = plot_fft_spectrum(y, sr)
    return plots


def save_temp_audio(file_bytes: bytes, suffix: str = ".wav") -> str:
    """Save audio bytes to a temporary file and return path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        return tmp.name
