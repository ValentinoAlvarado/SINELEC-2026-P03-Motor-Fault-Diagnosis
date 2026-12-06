"""Grouped leave-one-load-out evaluation and run provenance."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from p03.metrics import classification_metrics

LOGGER = logging.getLogger(__name__)


def git_commit(root: Path) -> str | None:
    """Return current Git commit if available."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def leave_one_group_out(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    group_column: str,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    """Evaluate by holding out each group; no window from a held-out group enters training."""
    required = set(feature_columns + [target_column, group_column])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty or frame[group_column].nunique() < 2:
        raise ValueError("At least two distinct groups are required.")
    if frame[target_column].isna().any() or frame[group_column].isna().any():
        raise ValueError("Target and group columns cannot contain missing values.")

    predictions: list[dict[str, Any]] = []
    for group in sorted(frame[group_column].unique(), key=str):
        train = frame[frame[group_column] != group]
        test = frame[frame[group_column] == group]
        if train[target_column].nunique() < 2:
            LOGGER.warning("Skipping held-out group %s: training partition has fewer than two classes", group)
            continue
        if model_name == "extra_trees":
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(n_estimators=300, random_state=seed, class_weight="balanced"),
            )
        elif model_name == "svm_rbf":
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                SVC(kernel="rbf", class_weight="balanced"),
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        model.fit(train[feature_columns], train[target_column])
        predicted = model.predict(test[feature_columns])
        for actual, estimate in zip(test[target_column], predicted, strict=True):
            predictions.append({"group": group, "y_true": actual, "y_pred": estimate})

    if not predictions:
        raise ValueError("No valid grouped folds could be evaluated.")
    result_frame = pd.DataFrame(predictions)
    metrics = classification_metrics(
        result_frame["y_true"].to_numpy(), result_frame["y_pred"].to_numpy()
    )
    return {
        "model": model_name,
        "split": "leave_one_group_out",
        "groups_evaluated": sorted(result_frame["group"].unique(), key=str),
        "n_predictions": len(result_frame),
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "accuracy": metrics["accuracy"],
        "confusion_matrix": metrics["confusion_matrix"],
        "labels": metrics["labels"],
        "per_class": metrics["per_class"],
        "predictions": predictions,
    }


def create_run_manifest(
    root: Path, config: dict[str, Any], data_sources: list[dict[str, Any]], status: str,
    metrics: dict[str, Any] | None = None, warnings: list[str] | None = None
) -> dict[str, Any]:
    """Create a unique, non-overwriting experiment manifest."""
    try:
        import numpy
        numpy_version = numpy.__version__
    except ImportError:
        numpy_version = None
    return {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(root),
        "software_version": "0.1.0",
        "configuration": config,
        "data_sources": data_sources,
        "models": config.get("experiment", {}).get("models", []),
        "seed": config.get("project", {}).get("seed"),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": numpy_version, "scikit_learn": sklearn.__version__},
        "metrics": metrics or {},
        "status": status,
        "warnings": warnings or [],
        "limitations": [
            "A successful software run is not evidence of scientific validity.",
            "Multimodal fusion is prohibited until acquisition pairing and synchronization are verified."
        ],
    }


def write_run_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Write a run manifest to a unique directory; never overwrite an existing run."""
    destination = output_dir / str(manifest["run_id"])
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
