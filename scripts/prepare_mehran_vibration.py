"""Build the real Mehran UET vibration feature table from the downloaded ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from p03.config import find_project_root, load_yaml_config
from p03.mehran_vibration import build_vibration_feature_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("data/raw/fm6xzxnf36-2.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/mehran_vibration_features.csv"))
    parser.add_argument("--window-samples", type=int, default=None)
    parser.add_argument("--overlap", type=float, default=None)
    args = parser.parse_args()

    root = find_project_root()
    config = load_yaml_config("configs/experiment.yaml", root)
    manifest = load_yaml_config(config["data"]["vibration_manifest"], root)["dataset"]
    zip_path = args.zip if args.zip.is_absolute() else root / args.zip
    output_path = args.output if args.output.is_absolute() else root / args.output
    window_samples = args.window_samples or int(config["signal"]["window_samples"])
    overlap = (
        args.overlap
        if args.overlap is not None
        else float(config["signal"]["overlap_fraction"])
    )
    frame, summary = build_vibration_feature_table(
        zip_path=zip_path,
        output_path=output_path,
        sampling_rate_hz=float(manifest["sampling_rate_hz"]),
        window_samples=window_samples,
        overlap_fraction=overlap,
    )
    summary_path = output_path.with_suffix(".audit.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "feature_table": str(output_path),
        "audit": str(summary_path),
        "shape": list(frame.shape),
        "complete_expected_design": summary["complete_expected_design"],
        "n_acquisitions": summary["n_acquisitions"],
        "n_windows": summary["n_windows"],
    }, indent=2))
    if not summary["complete_expected_design"]:
        raise SystemExit("Dataset inventory does not match the expected 36-acquisition design.")


if __name__ == "__main__":
    main()
