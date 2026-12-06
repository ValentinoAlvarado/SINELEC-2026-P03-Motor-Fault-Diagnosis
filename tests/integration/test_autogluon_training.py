"""AutoGluon integration tests using a deterministic fake predictor API."""

import sys
import types

import pandas as pd
import pytest
import yaml

from p03.models.autogluon_trainer import (
    train_autogluon_lolo,
    validate_autogluon_dataset,
)


def _frame() -> pd.DataFrame:
    rows = []
    for load in (100, 200, 300):
        for severity, base in (("healthy", 0.1), ("fault", 0.9)):
            for acquisition in range(2):
                for window in range(2):
                    rows.append({
                        "vibration__rms": base + 0.01 * acquisition + 0.001 * window,
                        "current__rms": base * 2 + 0.01 * acquisition + 0.001 * window,
                        "severity": severity,
                        "load_w": load,
                        "acquisition_id": f"acq-{acquisition}-{severity}",
                        "window_index": window,
                    })
    return pd.DataFrame(rows)


def _settings() -> dict:
    return {
        "problem_type": "multiclass",
        "eval_metric": "f1_macro",
        "presets": "medium_quality",
        "time_limit_seconds": 10,
        "num_bag_folds": 3,
        "num_stack_levels": 0,
        "num_cpus": 1,
        "verbosity": 0,
    }


def test_config_resolves_only_declared_modality_columns() -> None:
    frame = _frame()
    resolved = validate_autogluon_dataset(
        frame,
        {"vibration": {"feature_prefixes": ["vibration__"]}},
    )
    assert resolved == {"vibration": ["vibration__rms"]}


def test_identifier_and_future_columns_cannot_be_predictors() -> None:
    frame = _frame()
    with pytest.raises(ValueError, match="Forbidden"):
        validate_autogluon_dataset(
            frame,
            {"vibration": {"feature_columns": ["acquisition_id"]}},
        )
    frame["post_prediction_measurement"] = 123.0
    with pytest.raises(ValueError, match="Forbidden"):
        validate_autogluon_dataset(
            frame,
            {"vibration": {"feature_columns": ["post_prediction_measurement"]}},
        )


def test_inconsistent_acquisition_labels_are_rejected() -> None:
    frame = _frame()
    frame.loc[1, "severity"] = "fault"
    with pytest.raises(ValueError, match="inconsistent"):
        validate_autogluon_dataset(
            frame, {"vibration": {"feature_prefixes": ["vibration__"]}}
        )


def test_training_uses_grouped_outer_folds_and_persists_outputs(tmp_path, monkeypatch) -> None:
    calls = {"fit": [], "leaderboard": [], "predict": []}

    class FakePredictor:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, train_data, **kwargs):
            calls["fit"].append((train_data.copy(), self.kwargs, kwargs))
            self.training_data = train_data.copy()
            return self

        def leaderboard(self, *args, **kwargs):
            calls["leaderboard"].append((args, kwargs))
            return pd.DataFrame({"model": ["FakeModel"], "score_val": [0.5]})

        def predict(self, data):
            calls["predict"].append(data.copy())
            return pd.Series(["healthy"] * len(data), index=data.index)

        def model_names(self):
            return ["FakeModel"]

    ag = types.ModuleType("autogluon")
    ag.__version__ = "1.6.1"
    ag.__path__ = []
    tabular = types.ModuleType("autogluon.tabular")
    tabular.TabularPredictor = FakePredictor
    monkeypatch.setitem(sys.modules, "autogluon", ag)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular)

    result = train_autogluon_lolo(
        _frame(),
        ["vibration__rms"],
        "vibration",
        _settings(),
        tmp_path / "run",
        seed=42,
    )

    assert result["split"] == "leave_one_load_out"
    assert result["configuration"]["label_count_threshold"] == 1
    assert result["n_acquisitions"] == 12
    assert "recall" in result["per_class"]["healthy"]
    assert len(calls["fit"]) == 3
    assert len(calls["predict"]) == 3
    assert all(len(args) == 0 for args, _ in calls["leaderboard"])
    assert all(
        call_kwargs.get("learner_kwargs", {}).get("ignored_columns") == ["__ag_acquisition_group__"]
        and call_kwargs.get("learner_kwargs", {}).get("label_count_threshold") == 1
        for _, call_kwargs, _ in calls["fit"]
    )
    assert all(fit_kwargs["validation_structure"] == {"group_on": "__ag_acquisition_group__"} for _, _, fit_kwargs in calls["fit"])
    assert all("random_seed" not in fit_kwargs for _, _, fit_kwargs in calls["fit"])
    assert all(fit_kwargs["num_bag_folds"] == 8 for _, _, fit_kwargs in calls["fit"])
    assert all("tuning_data" not in fit_kwargs for _, _, fit_kwargs in calls["fit"])
    assert all("severity" not in data.columns for data in calls["predict"])
    for train_data, _, _ in calls["fit"]:
        assert "severity" in train_data
        assert "load_w" not in train_data
        assert "acquisition_id" not in train_data
        assert "__ag_acquisition_group__" in train_data
    assert (tmp_path / "run" / "metrics.json").is_file()
    assert (tmp_path / "run" / "acquisition_predictions.csv").is_file()
    assert len(list((tmp_path / "run").glob("fold_*/leaderboard_validation.csv"))) == 3


def test_autogluon_config_has_protocol_guards() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs/autogluon.yaml").read_text(encoding="utf-8"))
    assert config["autogluon"]["problem_type"] == "multiclass"
    assert config["autogluon"]["eval_metric"] == "f1_macro"
    assert config["integrity"]["outer_split"] == "leave_one_load_out"
    assert config["integrity"]["multimodal_fusion"] == "disabled"
    assert config["integrity"]["coral_adaptation"] == "disabled"
    assert config["autogluon"]["num_bag_folds"] >= 2



def test_run_manifest_contains_source_hash_and_model_versions(tmp_path, monkeypatch) -> None:
    import json

    import p03.models.autogluon_trainer as trainer

    frame = _frame()
    feature_path = tmp_path / "data" / "processed" / "features.csv"
    feature_path.parent.mkdir(parents=True)
    frame.to_csv(feature_path, index=False)

    def fake_train(frame, feature_columns, modality, settings, output_dir, seed,
                   target_column="severity", group_column="load_w",
                   acquisition_column="acquisition_id"):
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "macro_f1": 0.5,
            "balanced_accuracy": 0.5,
            "folds": [{"autogluon_version": "1.6.1"}],
            "comparison": {"autogluon_tabular": {"macro_f1": 0.5}},
            "acquisition_predictions_path": str(output_dir / "acquisition_predictions.csv"),
        }

    monkeypatch.setattr(trainer, "train_autogluon_lolo", fake_train)
    config = {
        "project": {"seed": 42},
        "paths": {"outputs_dir": "outputs"},
        "data": {"source_manifests": []},
        "autogluon": {
            **_settings(),
            "target_column": "severity",
            "group_column": "load_w",
            "acquisition_column": "acquisition_id",
            "enabled_modalities": ["vibration"],
            "modalities": {"vibration": {"feature_prefixes": ["vibration__"]}},
        },
        "experiment": {
            "models": ["extra_trees"],
            "model_parameters": {"extra_trees": {"n_estimators": 10}},
        },
    }
    results, manifest_path = trainer.run_autogluon_experiments(
        tmp_path, config, frame, feature_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert set(results) == {"vibration"}
    assert manifest["status"] == "completed"
    assert manifest["autogluon_version"] == "1.6.1"
    assert manifest["models"] == ["autogluon_tabular", "extra_trees"]
    assert manifest["data_sources"][0]["sha256"]
    assert manifest["evaluation_protocol"].startswith("Outer Leave-One-Load-Out")

 
def test_current_modality_is_rejected_even_if_enabled(tmp_path) -> None:
    import p03.models.autogluon_trainer as trainer

    frame = _frame()
    feature_path = tmp_path / "features.csv"
    frame.to_csv(feature_path, index=False)
    config = {"autogluon": {"enabled_modalities": ["current"], "modalities": {"current": {"feature_prefixes": ["current__"]}}}}
    with pytest.raises(ValueError, match="vibration only"):
        trainer.run_autogluon_experiments(tmp_path, config, frame, feature_path)
