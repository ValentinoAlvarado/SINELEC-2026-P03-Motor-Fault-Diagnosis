"""Tests for non-destructive data inventory and hash verification."""

import json
from pathlib import Path

from p03.data_audit import inventory_dataset, verify_inventory


def test_inventory_and_verify(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    source.mkdir()
    (source / "signal.csv").write_text("x\n1\n", encoding="utf-8")
    manifest_path = tmp_path / "inventory.json"
    manifest = inventory_dataset(source, manifest_path)
    assert manifest["file_count"] == 1
    assert verify_inventory(source, manifest_path)["valid"] is True
    (source / "signal.csv").write_text("x\n2\n", encoding="utf-8")
    assert verify_inventory(source, manifest_path)["valid"] is False


def test_inventory_refuses_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    source.mkdir()
    output = tmp_path / "inventory.json"
    output.write_text("{}", encoding="utf-8")
    try:
        inventory_dataset(source, output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Expected overwrite refusal")
