"""Parser and feature-table builder for the public Mehran UET vibration ZIP.

The ZIP contains one CSV per bearing-defect acquisition. Labels are parsed only
from the published filename convention; healthy recordings are inventoried but
excluded from ordinal defect-diameter training because their load conditions
are not documented as matched to the faulty acquisitions.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from p03.signals import extract_features

FAULT_FILE = re.compile(
    r"(?P<severity>\d+(?:\.\d+)?)\s*mm-bearing-faults/(?P<filename>[^/]+)$",
    re.IGNORECASE,
)
FILENAME = re.compile(
    r"(?P<severity>\d+(?:\.\d+)?)(?P<location>inner|outer)-(?P<load>\d+)watt",
    re.IGNORECASE,
)
AXIS_ALIASES = {
    "x": ("x-axis", "x axis", "x_axis"),
    "y": ("y-axis", "y axis", "y_axis"),
    "z": ("z-axis", "z axis", "z_axis"),
}


def _metadata(member: str) -> dict[str, Any] | None:
    """Return labels for a fault recording; return None for healthy/unknown files."""
    normalized = member.replace("\\", "/")
    match = FILENAME.search(Path(normalized).name)
    if not match or "bearing-faults/" not in normalized.lower():
        return None
    return {
        "severity": float(match.group("severity")),
        "fault_location": match.group("location").lower(),
        "load_w": int(match.group("load")),
    }


def _axis_columns(columns: list[str]) -> dict[str, str]:
    normalized = {str(column).strip().lower(): str(column) for column in columns}
    result: dict[str, str] = {}
    for axis, aliases in AXIS_ALIASES.items():
        found = next((normalized[name] for name in aliases if name in normalized), None)
        if found is None:
            raise ValueError(
                f"CSV is missing accelerometer {axis.upper()} column. "
                f"Observed columns: {columns}"
            )
        result[axis] = found
    return result


def build_vibration_feature_table(
    zip_path: Path,
    output_path: Path,
    sampling_rate_hz: float = 10_000.0,
    window_samples: int = 1_000,
    overlap_fraction: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract triaxial time/frequency features from all fault CSVs in the ZIP.

    The acquisition is the independent sampling unit. Windows are never split
    across acquisitions, and no healthy recordings are assigned synthetic
    severity/load labels.
    """
    zip_path = Path(zip_path)
    output_path = Path(output_path)
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    if sampling_rate_hz <= 0 or window_samples < 4:
        raise ValueError("sampling_rate_hz must be positive and window_samples >= 4.")
    if not 0 <= overlap_fraction < 1:
        raise ValueError("overlap_fraction must be in [0, 1).")

    rows: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    step = max(1, int(round(window_samples * (1.0 - overlap_fraction))))

    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(
            name for name in archive.namelist()
            if name.lower().endswith(".csv") and not name.endswith("/")
        )
        if not members:
            raise ValueError("The ZIP contains no CSV files.")

        for member in members:
            labels = _metadata(member)
            if labels is None:
                inventory.append({"member": member, "role": "excluded_unmatched_control"})
                continue

            with archive.open(member) as stream:
                signal_frame = pd.read_csv(stream, encoding="utf-8-sig", skipinitialspace=True)

            axes = _axis_columns(list(signal_frame.columns))
            numeric = signal_frame[[axes["x"], axes["y"], axes["z"]]].apply(
                pd.to_numeric, errors="coerce"
            )
            if numeric.isna().any().any():
                raise ValueError(f"Non-numeric or missing accelerometer samples in {member}")
            values = numeric.to_numpy(dtype=np.float64)
            if values.shape[0] < window_samples:
                raise ValueError(
                    f"{member} has {values.shape[0]} rows, fewer than window_samples={window_samples}"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite accelerometer values in {member}")

            acquisition_id = Path(member).as_posix()
            starts = range(0, len(values) - window_samples + 1, step)
            count = 0
            for window_index, start in enumerate(starts):
                window = values[start : start + window_samples]
                record: dict[str, Any] = {
                    **labels,
                    "acquisition_id": acquisition_id,
                    "window_index": window_index,
                    "sample_start": start,
                    "sample_stop": start + window_samples,
                    "modality": "vibration",
                }
                for axis_index, axis in enumerate(("x", "y", "z")):
                    features = extract_features(window[:, axis_index], sampling_rate_hz)
                    record.update({
                        f"vibration__{axis}__{name}": value
                        for name, value in features.items()
                    })
                rows.append(record)
                count += 1
            inventory.append({
                "member": member,
                "role": "fault_acquisition",
                **labels,
                "n_samples": int(len(values)),
                "n_windows": count,
                "acquisition_id": acquisition_id,
            })

    if not rows:
        raise ValueError("No valid fault acquisitions were parsed from the ZIP.")

    frame = pd.DataFrame(rows)
    expected_loads = {100, 200, 300}
    observed_loads = set(frame["load_w"].astype(int).unique())
    expected_severities = {0.7, 0.9, 1.1, 1.3, 1.5, 1.7}
    observed_severities = set(frame["severity"].astype(float).unique())
    observed_design = set(
        zip(
            frame["severity"].astype(float),
            frame["fault_location"].astype(str),
            frame["load_w"].astype(int),
            strict=True,
        )
    )
    expected_design = {
        (severity, location, load)
        for severity in expected_severities
        for location in ("inner", "outer")
        for load in expected_loads
    }
    summary = {
        "dataset": "Mehran UET Triaxial Bearing Vibration Dataset",
        "source_doi": "10.17632/fm6xzxnf36.2",
        "zip_path": str(zip_path),
        "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
        "sampling_rate_hz": sampling_rate_hz,
        "window_samples": window_samples,
        "overlap_fraction": overlap_fraction,
        "n_fault_csvs": sum(item["role"] == "fault_acquisition" for item in inventory),
        "n_excluded_csvs": sum(item["role"] != "fault_acquisition" for item in inventory),
        "n_acquisitions": int(frame["acquisition_id"].nunique()),
        "n_windows": int(len(frame)),
        "observed_loads_w": [int(value) for value in sorted(observed_loads)],
        "observed_severities_mm": sorted(observed_severities),
        "complete_expected_design": (
            observed_loads == expected_loads
            and observed_severities == expected_severities
            and observed_design == expected_design
            and frame.groupby(["severity", "fault_location", "load_w"])["acquisition_id"].nunique().eq(1).all()
            and frame["acquisition_id"].nunique() == 36
        ),
        "inventory": inventory,
        "exclusions": [
            "Healthy recordings excluded from ordinal defect-diameter modeling: pulley condition is not a matched load label.",
            "Fault location is retained as metadata, not used as a predictor.",
            "No current-signature records are fused with vibration acquisitions.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing feature table: {output_path}")
    frame.to_csv(output_path, index=False)
    return frame, summary
