"""Run grouped load-transfer baselines and optional CORAL from a feature table."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from p03.config import find_project_root, load_yaml_config
from p03.experiment import create_run_manifest, leave_one_group_out, write_run_manifest
from p03.schemas import read_feature_table, validate_feature_table
from p03.data_audit import sha256_file

def main() -> None:
    """Train configured baselines with fold-local preprocessing and optional CORAL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="CSV with features, labels, load_w and acquisition_id")
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()
    root = find_project_root()
    config = load_yaml_config(args.config, root)
    feature_path = args.features if args.features.is_absolute() else root / args.features
    target = config["experiment"]["target_labels"]
    group = config["experiment"]["group_column"]
    acquisition = config["experiment"]["acquisition_column"]
    # pandas infers numeric-looking labels such as defect diameters as floats.
    # Force the configured target to string so sklearn treats it as classes.
    frame = read_feature_table(feature_path, target)
    features = validate_feature_table(frame, target, group, acquisition)
    results = {}
    for model_name in config["experiment"]["models"]:
        for adaptation in config["experiment"]["domain_adaptation"]:
            key = f"{model_name}__{adaptation}"
            results[key] = leave_one_group_out(
                frame, features, target, group, model_name, config["project"]["seed"],
                acquisition_column=acquisition,
                model_params=config["experiment"]["model_parameters"].get(model_name, {}),
                adaptation=adaptation,
                coral_regularization=float(config["experiment"].get("coral_regularization", 1e-6)),
            )
    source_records = [{"path": str(feature_path), "sha256": sha256_file(feature_path), "role": "derived_feature_table"}]
    for manifest_key in ("vibration_manifest", "current_manifest"):
        source_manifest_path = root / config["data"][manifest_key]
        source_data = yaml.safe_load(source_manifest_path.read_text(encoding="utf-8"))["dataset"]
        source_records.append({"dataset_id": source_data["id"], "doi": source_data.get("doi"), "version": source_data.get("version"), "license": source_data.get("license"), "source_url": source_data.get("source_url"), "pairing_status": source_data.get("pairing", {}).get("status")})
    manifest = create_run_manifest(root, config, source_records, "completed", results)
    output = write_run_manifest(root / config["paths"]["outputs_dir"], manifest)
    (output.parent / "metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_id": manifest["run_id"], "manifest": str(output)}, indent=2))

if __name__ == "__main__":
    main()
