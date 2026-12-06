"""Train AutoGluon Tabular under the approved P03 grouped LOLO protocol."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


from p03.config import find_project_root, load_yaml_config
from p03.models.autogluon_trainer import run_autogluon_experiments
from p03.schemas import read_feature_table

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Execute independent modality experiments or return BLOCKED without fake metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/autogluon.yaml")
    parser.add_argument("--features", type=Path, default=None)
    args = parser.parse_args()
    root = find_project_root()
    config = load_yaml_config(args.config, root)
    feature_path = args.features or Path(config["data"]["feature_table"])
    if not feature_path.is_absolute():
        feature_path = root / feature_path
    if not feature_path.is_file():
        print(
            "BLOCKED: validated feature table is unavailable at "
            f"{feature_path}. No model, metrics, predictions or scientific manifest were created."
        )
        return 2
    try:
        frame = read_feature_table(feature_path, config['autogluon'].get('target_column', 'severity'))
        results, manifest_path = run_autogluon_experiments(
            root, config, frame, feature_path
        )
    except (ValueError, RuntimeError, KeyError, FileNotFoundError) as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print(json.dumps({
        "status": "COMPLETED",
        "manifest": str(manifest_path),
        "modalities": {
            name: {
                "macro_f1": result["macro_f1"],
                "balanced_accuracy": result["balanced_accuracy"],
                "comparison": result["comparison"],
            }
            for name, result in results.items()
        },
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
