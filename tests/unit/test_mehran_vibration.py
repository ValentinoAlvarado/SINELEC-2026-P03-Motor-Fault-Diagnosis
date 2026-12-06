"""Tests for the Mehran UET vibration parser and metadata contract."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from p03.mehran_vibration import build_vibration_feature_table, _metadata


def test_metadata_parses_fault_filename_and_excludes_healthy() -> None:
    labels = _metadata("fm6xzxnf36-2/0.7mm-bearing-faults/0.7outer-300watt-PzsIeS.csv")
    assert labels == {"severity": "0.7", "fault_location": "outer", "load_w": 300}
    assert _metadata("fm6xzxnf36-2/Healthy bearing data/Healthy with pulley.csv") is None


def test_build_feature_table_from_small_zip(tmp_path) -> None:
    archive_path = tmp_path / "sample.zip"
    output_path = tmp_path / "features.csv"
    signal = np.sin(np.linspace(0, 20 * np.pi, 24))
    csv = pd.DataFrame({
        "Time Stamp": ["12:00:00"] * 24,
        " X-axis": signal,
        " Y-axis": signal * 2,
        " Z-axis": signal * 3,
    }).to_csv(index=False)
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("ds/0.7mm-bearing-faults/0.7inner-100watt.csv", csv)
        archive.writestr("ds/Healthy bearing data/healthy.csv", csv)

    frame, audit = build_vibration_feature_table(
        archive_path, output_path, sampling_rate_hz=1000, window_samples=8, overlap_fraction=0.5
    )
    assert len(frame) == 5
    assert frame["acquisition_id"].nunique() == 1
    assert set(frame["severity"]) == {"0.7"}
    assert frame["severity"].dtype == object
    assert set(frame["load_w"]) == {100}
    assert audit["n_fault_csvs"] == 1
    assert audit["n_excluded_csvs"] == 1
    assert output_path.is_file()
    # The audit manifest must be directly JSON-serializable (no NumPy scalar leakage).
    json.dumps(audit)


def test_parser_refuses_to_overwrite_feature_table(tmp_path) -> None:
    archive_path = tmp_path / "sample.zip"
    output_path = tmp_path / "features.csv"
    signal = pd.DataFrame({" X-axis": [1, 2, 3, 4], " Y-axis": [1, 2, 3, 4], " Z-axis": [1, 2, 3, 4]})
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("ds/0.7mm-bearing-faults/0.7inner-100watt.csv", signal.to_csv(index=False))
    output_path.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_vibration_feature_table(archive_path, output_path, window_samples=4)
