"""Tests for signal validation, segmentation and features."""

import numpy as np
import pytest

from p03.signals import extract_features, segment_signal


def test_segment_signal_geometry() -> None:
    windows = segment_signal(np.arange(12), 4, 0.5)
    assert windows.shape == (5, 4)
    assert np.array_equal(windows[1], np.array([2, 3, 4, 5]))


def test_reject_nan_signal() -> None:
    with pytest.raises(ValueError):
        segment_signal(np.array([1.0, np.nan, 2.0]), 2, 0.0)


def test_features_are_finite_for_nonconstant_signal() -> None:
    result = extract_features(np.sin(np.linspace(0, 8 * np.pi, 128)), 10000)
    assert result["rms"] > 0
    assert np.isfinite(result["spectral_centroid_hz"])
