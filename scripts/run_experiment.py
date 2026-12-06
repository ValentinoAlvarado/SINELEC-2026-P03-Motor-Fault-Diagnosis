"""Run a grouped baseline experiment from a curated feature table."""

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
    parser.add_argument("--features", type=Path, required=True, help="CSV with feature, target and group columns")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--target", default="severity")
    parser.add_argument("--group", default="load_w")
    parser.add_argument("--model", choices=["extra_trees", "svm_rbf"], default="extra_trees")
    args = parser.parse_args()
    root = find_project_root()
    config = load_yaml_config(args.config, root)
    feature_path = args.features if args.features.is_absolute() else root / args.features
    frame = pd.read_csv(feature_path)
    excluded = {args.target, args.group, "acquisition_id", "window_index"}
    features = [column for column in frame.columns if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])]
    if not features:
        raise ValueError("No numeric feature columns found.")
    result = leave_one_group_out(frame, features, args.target, args.group, args.model, config["project"]["seed"])
    manifest = create_run_manifest(root, config, [{"path": str(feature_path), "sha256": "see data inventory"}], "completed", result)
    output = write_run_manifest(root / config["paths"]["outputs_dir"], manifest)
    (output.parent / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_id": manifest["run_id"], "manifest": str(output), "macro_f1": result["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
