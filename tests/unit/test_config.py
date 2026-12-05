"""Unit tests for configuration loading."""

from pathlib import Path

import pytest

from p03.config import load_yaml_config


def test_load_yaml_mapping(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 42\nname: p03\n", encoding="utf-8")
    assert load_yaml_config(config, root=tmp_path) == {"seed": 42, "name": "p03"}


def test_reject_non_mapping_yaml(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("- item\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml_config(config, root=tmp_path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config("missing.yaml", root=tmp_path)
