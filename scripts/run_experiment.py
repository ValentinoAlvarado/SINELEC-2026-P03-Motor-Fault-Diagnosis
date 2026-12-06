"""Run a grouped load-transfer baseline from a curated feature table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from p03.config import find_project_root, load_yaml_config
from p03.experiment import create_run_manifest, leave_one_group_out, write_run_manifest


def main() -> None:
    """Train and evaluate configured baselines on explicitly prepared features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="CSV with features, labels, load_w and acquisition_id")
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()
    root = find_project_root()
    config = load_yaml_config(args.config, root)
    feature_path = args.features if args.features.is_absolute() else root / args.features
    frame = pd.read_csv(feature_path)
    target = config["experiment"]["target_labels"]
    group = config["experiment"]["group_column"]
    acquisition = config["experiment"]["acquisition_column"]
    excluded = {target, group, acquisition, "window_index"}
    features = [column for column in frame.columns if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])]
    if not features:
        raise ValueError("No numeric feature columns found.")
    results = {}
    for model_name in config["experiment"]["models"]:
        results[model_name] = leave_one_group_out(
            frame, features, target, group, model_name, config["project"]["seed"],
            acquisition_column=acquisition,
            model_params=config["experiment"]["model_parameters"].get(model_name, {}),
        )
    manifest = create_run_manifest(
        root, config, [{"path": str(feature_path), "sha256": "recorded by data inventory"}],
        "completed", results,
    )
    output = write_run_manifest(root / config["paths"]["outputs_dir"], manifest)
    (output.parent / "metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_id": manifest["run_id"], "manifest": str(output)}, indent=2))


if __name__ == "__main__":
    main()
