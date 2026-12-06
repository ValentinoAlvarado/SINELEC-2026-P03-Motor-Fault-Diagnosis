"""Tests for CORAL covariance alignment."""

import numpy as np
import pytest

from p03.domain_adaptation import coral_align


def test_coral_aligns_source_covariance_to_target() -> None:
    rng = np.random.default_rng(42)
    source = rng.normal(size=(500, 2)) @ np.array([[3.0, 0.5], [0.2, 1.0]])
    target = rng.normal(size=(500, 2)) @ np.array([[0.8, 0.1], [1.2, 2.5]])
    aligned = coral_align(source, target)
    assert np.allclose(np.cov(aligned, rowvar=False), np.cov(target, rowvar=False), atol=0.15)


def test_coral_rejects_mismatched_feature_dimensions() -> None:
    with pytest.raises(ValueError):
        coral_align(np.ones((5, 2)), np.ones((5, 3)))
