"""Download files only from explicit URLs with trusted hashes and write provenance receipts."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from p03.acquisition import DownloadError, download_file
from p03.config import find_project_root


def main() -> None:
    """Download declared files and persist source/version/license/hash receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = (args.root or find_project_root()).resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    payload: dict[str, Any] = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    dataset = payload.get("dataset", {})
    downloads = dataset.get("downloads", payload.get("downloads", []))
    if not downloads:
        print("BLOCKED: no verified direct-file URLs and trusted SHA-256 values are declared.")
        raise SystemExit(2)

    receipts = []
    for item in downloads:
        try:
            destination = root / item["destination"]
            result = download_file(
                item["url"], destination, item["sha256"],
                retries=int(item.get("retries", 3)),
                timeout_seconds=int(item.get("timeout_seconds", 60)),
            )
            receipts.append({
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_id": dataset.get("id"),
                "dataset_version": dataset.get("version"),
                "source_url": item["url"],
                "source_record": dataset.get("doi") or dataset.get("source_url"),
                "license": dataset.get("license"),
                "units": dataset.get("units", {}),
                "destination": str(destination.relative_to(root)),
                **result,
            })
        except (KeyError, ValueError, DownloadError) as exc:
            logging.error("Download entry failed: %s", exc)
            raise SystemExit(1) from exc

    receipt_dir = root / "outputs" / "acquisition"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-receipt.json"
    receipt_path.write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    print(json.dumps({"receipt": str(receipt_path), "files": len(receipts)}, indent=2))


if __name__ == "__main__":
    main()
