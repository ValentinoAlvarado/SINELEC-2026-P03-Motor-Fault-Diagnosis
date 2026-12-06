"""Schema validation and loading for derived feature tables."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def read_feature_table(path: Path, target_column: str = "severity") -> pd.DataFrame:
    """Read CSV while preserving numeric-looking target labels as categories."""
    return pd.read_csv(path, dtype={target_column: "string"})

def validate_feature_table(frame: pd.DataFrame, target_column: str = "severity",
                           group_column: str = "load_w",
                           acquisition_column: str = "acquisition_id") -> list[str]:
    """Validate feature-table identity, labels, numeric features, and finite values."""
    required = {target_column, group_column, acquisition_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Feature table is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Feature table is empty.")
    if frame[[target_column, group_column, acquisition_column]].isna().any().any():
        raise ValueError("Target, group and acquisition identifiers must not be null.")
    if frame.groupby(acquisition_column, observed=True)[target_column].nunique().gt(1).any():
        raise ValueError("An acquisition contains more than one target label.")
    feature_columns = [column for column in frame.columns
                       if column not in required | {"window_index"}
                       and pd.api.types.is_numeric_dtype(frame[column])]
    if not feature_columns:
        raise ValueError("No numeric feature columns were found.")
    if frame[feature_columns].isin([float("inf"), float("-inf")]).any().any():
        raise ValueError("Feature table contains infinite values.")
    return feature_columns
