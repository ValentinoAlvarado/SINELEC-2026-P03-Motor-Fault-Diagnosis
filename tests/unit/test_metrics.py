"""Tests for classification metric output."""

import numpy as np
import pytest

from p03.metrics import classification_metrics


def test_metrics_report_macro_f1_and_confusion() -> None:
    result = classification_metrics(np.array([0, 1, 2]), np.array([0, 2, 2]))
    assert 0 <= result["macro_f1"] <= 1
    assert len(result["confusion_matrix"]) == 3


def test_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        classification_metrics(np.array([0, 1]), np.array([0]))
