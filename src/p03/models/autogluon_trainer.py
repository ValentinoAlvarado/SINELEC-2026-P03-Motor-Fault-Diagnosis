"""AutoGluon Tabular training under the approved acquisition-grouped LOLO protocol."""

from __future__ import annotations

import logging
import platform
from importlib.metadata import PackageNotFoundError, version as package_version
import random
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from p03.data_audit import sha256_file
from p03.experiment import (
    create_run_manifest,
    iter_leave_one_group_out,
    leave_one_group_out,
    write_run_manifest,
)
from p03.metrics import classification_metrics

LOGGER = logging.getLogger(__name__)
TARGET_COLUMN = "severity"
PROTECTED_COLUMNS = {
    "severity", "load_w", "acquisition_id", "window_index",
    "__ag_acquisition_group__",
}
LEAKAGE_NAME_FRAGMENTS = (
    "severity", "target", "label", "timestamp", "future_", "post_prediction",
    "after_prediction", "acquisition", "file_id", "filename", "sample_index",
    "window_index", "load_w",
)


def _resolve_features(
    frame: pd.DataFrame,
    modality: str,
    settings: dict[str, Any],
    protected_columns: set[str],
) -> list[str]:
    """Resolve explicitly declared modality features; never infer predictors by dtype."""
    explicit = list(settings.get("feature_columns", []))
    prefixes = tuple(settings.get("feature_prefixes", []))
    selected = explicit + [
        column for column in frame.columns
        if prefixes and column.startswith(prefixes) and column not in explicit
    ]
    if not selected:
        raise ValueError(
            f"No features configured/found for modality '{modality}'. "
            "Declare exact feature_columns or modality-specific feature_prefixes."
        )
    if len(selected) != len(set(selected)):
        raise ValueError(f"Duplicate feature declarations for modality '{modality}'.")
    missing = sorted(set(selected).difference(frame.columns))
    if missing:
        raise ValueError(f"Configured {modality} features are absent: {missing}")
    forbidden = PROTECTED_COLUMNS | protected_columns | set(settings.get("forbidden_columns", []))
    leaked = sorted(forbidden.intersection(selected))
    suspicious = sorted(
        column
        for column in selected
        if any(fragment in column.lower() for fragment in LEAKAGE_NAME_FRAGMENTS)
    )
    leaked = sorted(set(leaked).union(suspicious))
    if leaked:
        raise ValueError(f"Forbidden identifier/target/group/future columns selected: {leaked}")
    non_numeric = [
        column for column in selected
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"AutoGluon modality features must be numeric: {non_numeric}")
    if np.isinf(frame[selected].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"Infinite values found in {modality} feature columns.")
    return selected


def validate_autogluon_dataset(
    frame: pd.DataFrame,
    modality_config: dict[str, Any],
    target_column: str = TARGET_COLUMN,
    group_column: str = "load_w",
    acquisition_column: str = "acquisition_id",
) -> dict[str, list[str]]:
    """Validate target/group identity and resolve leakage-safe modality features."""
    required = {target_column, group_column, acquisition_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Feature dataset is empty.")
    if frame[list(required)].isna().any().any():
        raise ValueError("Target, load group and acquisition ID cannot contain nulls.")
    if frame[target_column].nunique() < 2:
        raise ValueError("Severity classification requires at least two target classes.")
    inconsistent = frame.groupby(
        [group_column, acquisition_column], observed=True
    )[target_column].nunique().gt(1).any()
    if inconsistent:
        raise ValueError("An acquisition contains inconsistent severity labels.")
    protected = {target_column, group_column, acquisition_column}
    return {
        modality: _resolve_features(frame, modality, settings, protected)
        for modality, settings in modality_config.items()
    }


def _make_group_key(load_value: Any, acquisition_id: Any) -> str:
    """Build an acquisition identity scoped to its operating load."""
    load_key = f"{type(load_value).__name__}:{load_value!s}"
    acquisition_key = f"{type(acquisition_id).__name__}:{acquisition_id!s}"
    return f"{load_key}::{acquisition_key}"


def _aggregate_acquisition_predictions(
    predictions: pd.DataFrame, group_column: str, acquisition_column: str
) -> pd.DataFrame:
    """Aggregate window predictions to one deterministic majority vote per acquisition."""
    rows: list[dict[str, Any]] = []
    for (load, acquisition), subset in predictions.groupby(
        [group_column, acquisition_column], sort=True, dropna=False
    ):
        true_labels = subset["y_true"].unique()
        if len(true_labels) != 1:
            raise ValueError(f"Acquisition {acquisition!r} has inconsistent target labels.")
        rows.append({
            group_column: load,
            acquisition_column: acquisition,
            "y_true": true_labels[0],
            "y_pred": subset["y_pred"].mode(dropna=False).iloc[0],
            "n_windows": int(len(subset)),
        })
    return pd.DataFrame(rows)


def train_autogluon_lolo(
    frame: pd.DataFrame,
    feature_columns: list[str],
    modality: str,
    settings: dict[str, Any],
    output_dir: Path,
    seed: int,
    target_column: str = TARGET_COLUMN,
    group_column: str = "load_w",
    acquisition_column: str = "acquisition_id",
) -> dict[str, Any]:
    """Train one AutoGluon predictor per held-out load and modality."""
    try:
        from autogluon.tabular import TabularPredictor
        import autogluon
        except ImportError as exc:
        raise RuntimeError(
            'AutoGluon Tabular is not installed. Install with '
            'python -m pip install -e ".[autogluon]".'
        ) from exc

    try:
        autogluon_version = package_version("autogluon.tabular")
    except PackageNotFoundError:
        autogluon_version = getattr(autogluon, "__version__", "unknown")

    if settings.get("problem_type") != "multiclass":
        raise ValueError("P03 severity classification is explicitly configured as multiclass.")
    if settings.get("eval_metric") not in {"f1_macro", "balanced_accuracy"}:
        raise ValueError("AutoGluon eval_metric must be f1_macro or balanced_accuracy.")
    if settings.get("presets") not in {"medium_quality", "good_quality"}:
        raise ValueError("Only medium_quality and good_quality presets are approved.")
    if int(settings.get("time_limit_seconds", 0)) <= 0:
        raise ValueError("time_limit_seconds must be a positive integer.")
    bag_folds = int(settings["num_bag_folds"])
    stack_levels = int(settings["num_stack_levels"])
    if bag_folds < 2:
        raise ValueError("num_bag_folds must be >= 2 for acquisition-grouped bagging.")
    if stack_levels < 0:
        raise ValueError("num_stack_levels cannot be negative.")
    label_count_threshold = int(settings.get("label_count_threshold", 1))
    if label_count_threshold < 1:
        raise ValueError("label_count_threshold must be a positive integer.")
    if frame[group_column].nunique() < 2:
        raise ValueError("LOLO requires at least two distinct operating loads.")

    output_dir.mkdir(parents=True, exist_ok=False)
    window_predictions: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    expected_classes = set(frame[target_column].unique())

    for fold_index, (held_out_load, train, test) in enumerate(
        iter_leave_one_group_out(frame, group_column, target_column, acquisition_column),
        start=1,
    ):
        if set(train[target_column].unique()) != expected_classes:
            raise ValueError(
                f"Training loads for held-out load {held_out_load!r} do not contain all "
                "severity classes. Refusing incomplete-class training."
            )
        train_data = train[feature_columns + [target_column]].copy()
        test_data = test[feature_columns].copy()
        train_data["__ag_acquisition_group__"] = [
            _make_group_key(load, acquisition)
            for load, acquisition in zip(
                train[group_column], train[acquisition_column], strict=True
            )
        ]
        test_groups = {
            _make_group_key(load, acquisition)
            for load, acquisition in zip(test[group_column], test[acquisition_column], strict=True)
        }
        train_groups = set(train_data["__ag_acquisition_group__"])
        if train_groups.intersection(test_groups):
            raise ValueError("Acquisition leakage detected between LOLO train and test.")
        if len(train_groups) < bag_folds:
            raise ValueError(
                f"Fold {held_out_load!r} has {len(train_groups)} training acquisitions, "
                f"fewer than configured num_bag_folds={bag_folds}."
            )

        for validation_group in train_groups:
            inner_training = train_data.loc[
                train_data["__ag_acquisition_group__"] != validation_group, target_column
            ]
            if set(inner_training.unique()) != expected_classes:
                raise ValueError(
                    f"AutoGluon inner LeaveOneGroupOut fold for acquisition {validation_group!r} "
                    "would omit one or more severity classes. Increase acquisition coverage; "
                    "the held-out load will not be used to repair this split."
                )
        fold_dir = output_dir / f"fold_{fold_index:02d}_load_{str(held_out_load).replace('/', '_')}"
        predictor_path = fold_dir / "model"
        fold_dir.mkdir(parents=True, exist_ok=False)
        predictor = TabularPredictor(
            label=target_column,
            problem_type=str(settings["problem_type"]),
            eval_metric=str(settings["eval_metric"]),
            path=str(predictor_path),
            learner_kwargs={
                "ignored_columns": ["__ag_acquisition_group__"],
                "label_count_threshold": label_count_threshold,
            },
            verbosity=int(settings.get("verbosity", 0)),
        )
        random.seed(seed + fold_index)
        np.random.seed(seed + fold_index)
        predictor.fit(
            train_data=train_data,
            time_limit=int(settings["time_limit_seconds"]),
            presets=str(settings["presets"]),
            num_bag_folds=len(train_groups),
            num_stack_levels=stack_levels,
            validation_structure={"group_on": "__ag_acquisition_group__"},
            num_cpus=settings.get("num_cpus", "auto"),
            num_gpus=0,
        )

        # leaderboard() without test_data reports grouped internal validation scores only.
        leaderboard = predictor.leaderboard(silent=True)
        leaderboard_path = fold_dir / "leaderboard_validation.csv"
        leaderboard.to_csv(leaderboard_path, index=False)

        predicted = predictor.predict(test_data).astype(str).to_numpy()
        actual = test[target_column].astype(str).to_numpy()
        window_predictions.append(pd.DataFrame({
            group_column: test[group_column].to_numpy(),
            acquisition_column: test[acquisition_column].to_numpy(),
            "y_true": actual,
            "y_pred": predicted,
        }))
        fold_records.append({
            "fold": fold_index,
            "held_out_load": held_out_load,
            "n_train_windows": int(len(train)),
            "n_test_windows": int(len(test)),
            "n_train_acquisitions": int(len(train_groups)),
            "n_test_acquisitions": int(len(test_groups)),
            "model_path": str(predictor_path),
            "leaderboard_validation_path": str(leaderboard_path),
            "autogluon_models": predictor.model_names(),
            "autogluon_version": autogluon_version,
        })

    all_window_predictions = pd.concat(window_predictions, ignore_index=True)
    acquisition_predictions = _aggregate_acquisition_predictions(
        all_window_predictions, group_column, acquisition_column
    )
    metrics = classification_metrics(
        acquisition_predictions["y_true"].to_numpy(),
        acquisition_predictions["y_pred"].to_numpy(),
    )
    all_window_predictions.to_csv(output_dir / "window_predictions.csv", index=False)
    acquisition_predictions.to_csv(output_dir / "acquisition_predictions.csv", index=False)
    result = {
        "model": "autogluon_tabular",
        "modality": modality,
        "problem_type": settings["problem_type"],
        "eval_metric": settings["eval_metric"],
        "feature_columns": feature_columns,
        "split": "leave_one_load_out",
        "inner_validation": (
            "AutoGluon group-disjoint validation_structure grouped by acquisition within outer training loads; one fold per training acquisition"
        ),
        "inner_selection_metric_unit": "window",
        "primary_unit": "acquisition_majority_vote",
        "n_acquisitions": int(len(acquisition_predictions)),
        "n_window_predictions": int(len(all_window_predictions)),
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "accuracy": metrics["accuracy"],
        "confusion_matrix": metrics["confusion_matrix"],
        "labels": metrics["labels"],
        "per_class": metrics["per_class"],
        "folds": fold_records,
        "feature_importance_status": (
            "not_computed: no independent feature-importance validation protocol configured"
        ),
        "window_predictions_path": str(output_dir / "window_predictions.csv"),
        "acquisition_predictions_path": str(output_dir / "acquisition_predictions.csv"),
        "configuration": {
            key: settings.get(key, 1 if key == "label_count_threshold" else None)
            for key in (
                "problem_type", "eval_metric", "presets", "time_limit_seconds",
                "num_bag_folds", "num_stack_levels", "num_cpus", "label_count_threshold",
            )
        },
        "seed_note": (
            f"Project seed {seed} seeds Python and NumPy; deterministic "
            "behavior is not guaranteed across all AutoGluon model backends."
        ),
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    import json
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def run_autogluon_experiments(
    root: Path, config: dict[str, Any], frame: pd.DataFrame, feature_table_path: Path
) -> tuple[dict[str, Any], Path]:
    """Run independent modality models and persist a project-standard run manifest."""
    settings = config["autogluon"]
    configured_modalities = settings.get("modalities", {})
    enabled_modalities = settings.get("enabled_modalities", ["vibration"])
    if enabled_modalities != ["vibration"]:
        raise ValueError("P03 currently permits AutoGluon on vibration only; current and multimodal experiments remain on HOLD.")
    if set(configured_modalities) != {"vibration"}:
        raise ValueError("AutoGluon configuration must declare vibration only; current features are not paired/synchronized.")
    modalities = validate_autogluon_dataset(
        frame,
        configured_modalities,
        target_column=settings.get("target_column", TARGET_COLUMN),
        group_column=settings.get("group_column", "load_w"),
        acquisition_column=settings.get("acquisition_column", "acquisition_id"),
    )
    run_id = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    model_root = root / config["paths"]["outputs_dir"] / "autogluon" / run_id
    results: dict[str, Any] = {}
    for modality, features in modalities.items():
        modality_result = train_autogluon_lolo(
            frame, features, modality, settings, model_root / modality,
            int(config["project"]["seed"]),
            settings.get("target_column", TARGET_COLUMN),
            settings.get("group_column", "load_w"),
            settings.get("acquisition_column", "acquisition_id"),
        )
        baseline_results = {
            model_name: leave_one_group_out(
                frame, features,
                settings.get("target_column", TARGET_COLUMN),
                settings.get("group_column", "load_w"),
                model_name,
                int(config["project"]["seed"]),
                acquisition_column=settings.get("acquisition_column", "acquisition_id"),
                model_params=config["experiment"]["model_parameters"].get(model_name, {}),
                adaptation="none",
            )
            for model_name in config["experiment"]["models"]
        }
        modality_result["baselines_same_outer_folds"] = baseline_results
        for baseline_name, baseline in baseline_results.items():
            pd.DataFrame(baseline["acquisition_predictions"]).to_csv(
                model_root / modality / f"baseline_{baseline_name}_acquisition_predictions.csv",
                index=False,
            )
        modality_result["comparison"] = {
            "autogluon_tabular": {
                "macro_f1": modality_result["macro_f1"],
                "balanced_accuracy": modality_result["balanced_accuracy"],
            },
            **{
                name: {
                    "macro_f1": values["macro_f1"],
                    "balanced_accuracy": values["balanced_accuracy"],
                }
                for name, values in baseline_results.items()
            },
        }
        results[modality] = modality_result
        import json
        (model_root / modality / "metrics.json").write_text(
            json.dumps(modality_result, indent=2, default=str), encoding="utf-8"
        )
        (model_root / modality / "comparison.json").write_text(
            json.dumps(modality_result["comparison"], indent=2), encoding="utf-8"
        )
    data_sources = [{
        "path": str(feature_table_path.relative_to(root)),
        "sha256": sha256_file(feature_table_path),
        "role": "derived_feature_table",
    }]
    for source_manifest in config["data"].get("source_manifests", []):
        source_path = root / source_manifest
        source_payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))["dataset"]
        data_sources.append({
            "manifest_path": str(source_path.relative_to(root)),
            "dataset_id": source_payload.get("id"),
            "doi": source_payload.get("doi"),
            "version": source_payload.get("version"),
            "license": source_payload.get("license"),
            "source_url": source_payload.get("source_url"),
            "pairing_status": source_payload.get("pairing", {}).get("status"),
        })
    manifest = create_run_manifest(
        root, config, data_sources, "completed", {"autogluon": results}
    )
    manifest["run_id"] = run_id
    manifest["models"] = ["autogluon_tabular", *config["experiment"]["models"]]
    manifest["autogluon_version"] = results[next(iter(results))]["folds"][0]["autogluon_version"]
    manifest["evaluation_protocol"] = (
        "Outer Leave-One-Load-Out; inner AutoGluon group-disjoint bagging with one validation fold per acquisition within outer training loads; held-out load excluded from model selection. Primary metrics use acquisition majority vote."
    )
    manifest_path = write_run_manifest(
        root / config["paths"]["outputs_dir"] / "manifests", manifest
    )
    return results, manifest_path
