"""Signal validation, windowing, and deterministic feature extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew


def validate_signal(signal: np.ndarray) -> np.ndarray:
    """Validate a finite, non-empty one-dimensional signal and return float64 data."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Signal must be a non-empty one-dimensional array.")
    if not np.isfinite(values).all():
        raise ValueError("Signal contains NaN or infinite values.")
    return values


def segment_signal(signal: np.ndarray, window_samples: int, overlap_fraction: float) -> np.ndarray:
    """Create overlapping windows; reject invalid geometry and never pad/truncate silently."""
    values = validate_signal(signal)
    if window_samples < 2:
        raise ValueError("window_samples must be at least 2.")
    if not 0 <= overlap_fraction < 1:
        raise ValueError("overlap_fraction must be in [0, 1).")
    step = max(1, int(round(window_samples * (1 - overlap_fraction))))
    if values.size < window_samples:
        raise ValueError("Signal is shorter than one complete window.")
    starts = range(0, values.size - window_samples + 1, step)
    return np.stack([values[start : start + window_samples] for start in starts])


def extract_features(window: np.ndarray, sampling_rate_hz: float) -> dict[str, float]:
    """Extract interpretable time and frequency domain features from one signal window."""
    values = validate_signal(window)
    if values.size < 4 or sampling_rate_hz <= 0:
        raise ValueError("At least four samples and a positive sampling rate are required.")
    centered = values - np.mean(values)
    rms = float(np.sqrt(np.mean(np.square(centered))))
    peak = float(np.max(np.abs(centered)))
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate_hz)
    total_energy = float(np.sum(spectrum))
    spectral_centroid = float(np.sum(frequencies * spectrum) / total_energy) if total_energy else 0.0
    is_constant = bool(np.std(values) == 0)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "rms": rms,
        "peak": peak,
        "crest_factor": float(peak / rms) if rms > 0 else 0.0,
        "kurtosis_fisher": 0.0 if is_constant else float(kurtosis(values, fisher=True, bias=False)),
        "skewness": 0.0 if is_constant else float(skew(values, bias=False)),
        "spectral_energy": total_energy,
        "spectral_centroid_hz": spectral_centroid,
    }


def windows_to_feature_rows(
    signal: np.ndarray, sampling_rate_hz: float, window_samples: int, overlap_fraction: float
) -> list[dict[str, Any]]:
    """Convert a signal to feature rows with deterministic window indices."""
    windows = segment_signal(signal, window_samples, overlap_fraction)
    return [
        {"window_index": index, **extract_features(window, sampling_rate_hz)}
        for index, window in enumerate(windows)
    ]
