"""Evaluation metrics for imbalanced multiclass severity classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Return global and per-class metrics without hiding absent-class behavior."""
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1 or true.size == 0 or true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays of equal length.")
    labels = np.unique(np.concatenate([true, pred]))
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
        "labels": labels.tolist(),
        "per_class": classification_report(true, pred, labels=labels, output_dict=True, zero_division=0),
    }
