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
