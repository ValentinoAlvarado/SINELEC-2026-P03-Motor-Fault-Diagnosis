"""CLI tests for explicit blocked behavior when data are unavailable."""

from pathlib import Path

from scripts.train_autogluon import main


def test_cli_returns_blocked_without_creating_metrics(monkeypatch, capsys) -> None:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        "sys.argv",
        ["train_autogluon.py", "--config", "configs/autogluon.yaml",
         "--features", "data/processed/not_present.csv"],
    )
    assert main() == 2
    output = capsys.readouterr().out
    assert "BLOCKED" in output
    assert "No model, metrics, predictions" in output


def test_cli_preserves_numeric_looking_severity_labels(tmp_path, monkeypatch, capsys) -> None:
    import pandas as pd
    import scripts.train_autogluon as cli

    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    feature_path = tmp_path / "features.csv"
    pd.DataFrame({
        "vibration__rms": [0.1, 0.2, 0.3],
        "severity": ["0.7", "0.9", "1.1"],
        "load_w": [100, 200, 300],
        "acquisition_id": ["a", "b", "c"],
    }).to_csv(feature_path, index=False)
    captured = {}

    def fake_run(root, config, frame, path):
        captured["dtype"] = str(frame["severity"].dtype)
        captured["labels"] = set(frame["severity"])
        return ({"vibration": {
            "macro_f1": 0.5,
            "balanced_accuracy": 0.5,
            "comparison": {"autogluon_tabular": {"macro_f1": 0.5}},
        }}, tmp_path / "manifest.json")

    monkeypatch.setattr(cli, "run_autogluon_experiments", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        ["train_autogluon.py", "--config", "configs/autogluon.yaml", "--features", str(feature_path)],
    )
    assert cli.main() == 0
    assert captured["dtype"] == "string"
    assert captured["labels"] == {"0.7", "0.9", "1.1"}
    assert '"status": "COMPLETED"' in capsys.readouterr().out
