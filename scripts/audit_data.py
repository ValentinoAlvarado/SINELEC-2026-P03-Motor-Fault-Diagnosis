"""Audit a local dataset tree and export a SHA-256 inventory."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from p03.data_audit import inventory_dataset


def main() -> None:
    """Run a non-destructive dataset inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("outputs/data_inventory.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = inventory_dataset(args.root, args.output)
    print(json.dumps({k: manifest[k] for k in ("file_count", "total_bytes")}, indent=2))


if __name__ == "__main__":
    main()
