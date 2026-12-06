"""Download files only when a manifest supplies verified direct HTTPS URLs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

from p03.acquisition import DownloadError, download_file
from p03.config import find_project_root


def main() -> None:
    """Process explicit download entries; report metadata landing pages as blocked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = (args.root or find_project_root()).resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    payload: dict[str, Any] = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    downloads = payload.get("downloads", [])
    if not downloads:
        print("BLOCKED: manifest has no verified direct-file URLs. Landing pages are not download endpoints.")
        raise SystemExit(2)
    for item in downloads:
        try:
            result = download_file(
                item["url"], root / item["destination"], item.get("sha256"),
                retries=int(item.get("retries", 3)),
            )
            print(result)
        except (KeyError, ValueError, DownloadError) as exc:
            logging.error("Download entry failed: %s", exc)
            raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
