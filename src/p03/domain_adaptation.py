"""Unsupervised domain adaptation methods with explicit transductive semantics."""

from __future__ import annotations

import numpy as np


def coral_align(
    source: np.ndarray,
    target_unlabeled: np.ndarray,
    regularization: float = 1e-6,
) -> np.ndarray:
    """Align source feature covariance to an unlabeled target domain (CORAL).

    This is transductive adaptation: target feature vectors may be used without
    labels. Target labels must never be passed to this function or used in model
    selection. Rows are samples and columns are features.
    """
    source_values = np.asarray(source, dtype=np.float64)
    target_values = np.asarray(target_unlabeled, dtype=np.float64)
    if source_values.ndim != 2 or target_values.ndim != 2:
        raise ValueError("Source and target must be two-dimensional feature matrices.")
    if source_values.shape[1] != target_values.shape[1] or source_values.shape[0] < 2 or target_values.shape[0] < 2:
        raise ValueError("Domains must have equal feature counts and at least two samples each.")
    if not np.isfinite(source_values).all() or not np.isfinite(target_values).all():
        raise ValueError("CORAL inputs must be finite after fold-local imputation.")
    if regularization <= 0:
        raise ValueError("regularization must be positive.")

    source_mean = source_values.mean(axis=0)
    target_mean = target_values.mean(axis=0)
    source_centered = source_values - source_mean
    target_centered = target_values - target_mean
    source_cov = np.cov(source_centered, rowvar=False) + regularization * np.eye(source_values.shape[1])
    target_cov = np.cov(target_centered, rowvar=False) + regularization * np.eye(target_values.shape[1])

    def matrix_power_symmetric(matrix: np.ndarray, exponent: float) -> np.ndarray:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.maximum(eigenvalues, regularization)
        return (eigenvectors * np.power(eigenvalues, exponent)) @ eigenvectors.T

    transform = matrix_power_symmetric(source_cov, -0.5) @ matrix_power_symmetric(target_cov, 0.5)
    return source_centered @ transform + target_mean
