"""Dataset manifest consistency checks."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_mehran_source_manifests_are_distinct_and_cite_versions() -> None:
    vibration = yaml.safe_load((ROOT / "configs/mehran_vibration_manifest.yaml").read_text())["dataset"]
    current = yaml.safe_load((ROOT / "configs/mehran_current_manifest.yaml").read_text())["dataset"]
    assert vibration["doi"] == "10.17632/fm6xzxnf36.2"
    assert current["doi"] == "10.17632/gxdd74czwh.1"
    assert vibration["license"] == current["license"] == "CC-BY-4.0"
    assert vibration["pairing"]["status"] == current["pairing"]["status"] == "UNVERIFIED"
    assert vibration["download"]["direct_file_urls"] == []
    assert current["download"]["direct_file_urls"] == []
