"""Tests for derived feature table schema and CSV loading."""
import pandas as pd
import pytest
from p03.schemas import read_feature_table, validate_feature_table

def test_valid_feature_table() -> None:
    frame = pd.DataFrame({"rms": [0.1, 0.2], "severity": ["healthy", "fault"],
                          "load_w": [100, 200], "acquisition_id": ["a", "b"]})
    assert validate_feature_table(frame) == ["rms"]

def test_csv_loader_preserves_numeric_looking_targets_as_classes(tmp_path) -> None:
    path = tmp_path / "features.csv"
    pd.DataFrame({"rms": [0.1, 0.2, 0.3], "severity": ["0.7", "0.9", "1.1"],
                  "load_w": [100, 200, 300], "acquisition_id": ["a", "b", "c"]}).to_csv(path, index=False)
    loaded = read_feature_table(path, "severity")
    assert str(loaded["severity"].dtype) == "string"
    assert set(loaded["severity"]) == {"0.7", "0.9", "1.1"}
    assert validate_feature_table(loaded) == ["rms"]

def test_rejects_inconsistent_acquisition_labels() -> None:
    frame = pd.DataFrame({"rms": [0.1, 0.2], "severity": ["healthy", "fault"],
                          "load_w": [100, 100], "acquisition_id": ["a", "a"]})
    with pytest.raises(ValueError):
        validate_feature_table(frame)
