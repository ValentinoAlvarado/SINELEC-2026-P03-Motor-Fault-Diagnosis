"""Tests for derived feature table schema validation."""

import pandas as pd
import pytest

from p03.schemas import validate_feature_table


def test_valid_feature_table() -> None:
    frame = pd.DataFrame({
        "rms": [0.1, 0.2], "severity": ["healthy", "fault"],
        "load_w": [100, 200], "acquisition_id": ["a", "b"],
    })
    assert validate_feature_table(frame) == ["rms"]


def test_rejects_inconsistent_acquisition_labels() -> None:
    frame = pd.DataFrame({
        "rms": [0.1, 0.2], "severity": ["healthy", "fault"],
        "load_w": [100, 100], "acquisition_id": ["a", "a"],
    })
    with pytest.raises(ValueError):
        validate_feature_table(frame)
