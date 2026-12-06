"""Grouped load-transfer evaluation and reproducible run provenance."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from p03.metrics import classification_metrics
from p03.domain_adaptation import coral_align

LOGGER = logging.getLogger(__name__)


def iter_leave_one_group_out(
    frame: pd.DataFrame,
    group_column: str,
    target_column: str,
    acquisition_column: str,
) -> Iterator[tuple[Any, pd.DataFrame, pd.DataFrame]]:
    """Yield the project's exact Leave-One-Load-Out train/test partitions.

    Acquisition identity is scoped to its operating group. Every window from an
    acquisition remains in one partition; labels are checked before yielding.
    """
    required = {group_column, target_column, acquisition_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns for LOLO: {missing}")
    if frame.empty or frame[group_column].nunique() < 2:
        raise ValueError("At least two distinct operating groups are required.")
    if frame[[target_column, group_column, acquisition_column]].isna().any().any():
        raise ValueError("Target, group, and acquisition columns cannot contain missing values.")
    inconsistent = frame.groupby(
        [group_column, acquisition_column], observed=True
    )[target_column].nunique().gt(1).any()
    if inconsistent:
        raise ValueError("Each acquisition must have exactly one ground-truth target label.")
    for held_out_group in sorted(frame[group_column].unique(), key=str):
        train = frame.loc[frame[group_column] != held_out_group].copy()
        test = frame.loc[frame[group_column] == held_out_group].copy()
        yield held_out_group, train, test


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
    acquisition_column: str = "acquisition_id",
    model_params: dict[str, Any] | None = None,
    adaptation: str = "none",
    coral_regularization: float = 1e-6,
) -> dict[str, Any]:
    """Hold out each operating group and score acquisition-level majority votes.

    Every window from a held-out group is excluded from training. The primary
    metrics weight each acquisition once, regardless of its number of windows.
    """
    params = model_params or {}
    required = set(feature_columns + [target_column, group_column, acquisition_column])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    predictions: list[dict[str, Any]] = []
    skipped_groups: list[Any] = []
    for group, train, test in iter_leave_one_group_out(
        frame, group_column, target_column, acquisition_column
    ):
        if train[target_column].nunique() < 2:
            LOGGER.warning(
                "Skipping held-out group %s: training partition has fewer than two classes",
                group,
            )
            skipped_groups.append(group)
            continue
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(train[feature_columns])
        x_test = imputer.transform(test[feature_columns])
        if adaptation == "coral":
            x_train = coral_align(x_train, x_test, regularization=coral_regularization)
        elif adaptation != "none":
            raise ValueError(f"Unsupported domain adaptation: {adaptation}")
        if model_name == "extra_trees":
            model = ExtraTreesClassifier(
                    n_estimators=int(params.get("n_estimators", 300)),
                    random_state=seed,
                    class_weight="balanced",
                    min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                )
        elif model_name == "svm_rbf":
            model = make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    C=float(params.get("C", 1.0)),
                    gamma=params.get("gamma", "scale"),
                    class_weight="balanced",
                ),
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        model.fit(x_train, train[target_column])
        predicted = model.predict(x_test)
        for acquisition, actual, estimate in zip(
            test[acquisition_column], test[target_column], predicted, strict=True
        ):
            predictions.append({
                "group": group,
                "acquisition_id": acquisition,
                "y_true": actual,
                "y_pred": estimate,
            })

    if not predictions:
        raise ValueError("No valid grouped folds could be evaluated.")
    window_frame = pd.DataFrame(predictions)
    acquisition_predictions: list[dict[str, Any]] = []
    for (group, acquisition), subset in window_frame.groupby(
        ["group", acquisition_column], sort=True
    ):
        truth_values = subset["y_true"].unique()
        if len(truth_values) != 1:
            raise ValueError(f"Inconsistent true labels within acquisition {acquisition}.")
        # pandas mode is deterministic for ties (sorted by value).
        majority_vote = subset["y_pred"].mode(dropna=False).iloc[0]
        acquisition_predictions.append({
            "acquisition_id": acquisition,
            "group": group,
            "y_true": truth_values[0],
            "y_pred": majority_vote,
            "n_windows": len(subset),
        })

    primary = classification_metrics(
        pd.Series([x["y_true"] for x in acquisition_predictions]).to_numpy(),
        pd.Series([x["y_pred"] for x in acquisition_predictions]).to_numpy(),
    )
    window_metrics = classification_metrics(
        window_frame["y_true"].to_numpy(), window_frame["y_pred"].to_numpy()
    )
    return {
        "model": model_name,
        "model_parameters": params,
        "domain_adaptation": adaptation,
        "adaptation_semantics": (
            "transductive_unlabeled_target_features" if adaptation == "coral" else "none"
        ),
        "split": "leave_one_group_out",
        "primary_unit": "acquisition_majority_vote",
        "groups_evaluated": sorted(window_frame["group"].unique(), key=str),
        "groups_skipped": skipped_groups,
        "n_acquisitions": len(acquisition_predictions),
        "n_window_predictions": len(window_frame),
        "macro_f1": primary["macro_f1"],
        "balanced_accuracy": primary["balanced_accuracy"],
        "accuracy": primary["accuracy"],
        "confusion_matrix": primary["confusion_matrix"],
        "labels": primary["labels"],
        "per_class": primary["per_class"],
        "window_level_metrics": {
            "macro_f1": window_metrics["macro_f1"],
            "balanced_accuracy": window_metrics["balanced_accuracy"],
            "accuracy": window_metrics["accuracy"],
        },
        "acquisition_predictions": acquisition_predictions,
    }


def create_run_manifest(
    root: Path,
    config: dict[str, Any],
    data_sources: list[dict[str, Any]],
    status: str,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Create a unique experiment manifest with environment and provenance."""
    import numpy

    try:
        import torch
        accelerator = {
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except ImportError:
        accelerator = {
            "torch": None,
            "cuda_available": False,
            "cuda_version": None,
            "gpu_names": [],
        }

    return {
        "run_id": (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:8]
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(root),
        "software_version": "0.1.0",
        "configuration": config,
        "data_sources": data_sources,
        "models": config.get("experiment", {}).get("models", []),
        "seed": config.get("project", {}).get("seed"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__,
            "accelerator": accelerator,
        },
        "metrics": metrics or {},
        "status": status,
        "warnings": warnings or [],
        "limitations": [
            "A successful software run is not evidence of scientific validity.",
            "Multimodal fusion is prohibited until acquisition pairing and synchronization "
            "are verified.",
        ],
    }


def write_run_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Write a run manifest to a unique directory; never overwrite an existing run."""
    destination = output_dir / str(manifest["run_id"])
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
