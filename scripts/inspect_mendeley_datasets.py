"""Inspect public Mendeley Data records and write a reproducible file inventory.

This command only reads public metadata. It does not download or modify dataset files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API_ROOT = "https://api.data.mendeley.com/datasets"
SOURCES = {
    "vibration": ("fm6xzxnf36", 2),
    "current": ("gxdd74czwh", 1),
}


class MendeleyAPIError(RuntimeError):
    """Raised when Mendeley metadata cannot be retrieved or parsed."""


def _get_json(url: str, timeout: int = 45) -> Any:
    headers = {
        "Accept": "application/vnd.mendeley-public-dataset.1+json, application/json",
        "User-Agent": "SINELEC-2026-P03/0.1 (research metadata audit)",
    }
    token = os.environ.get("MENDELEY_ACCESS_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise MendeleyAPIError(f"Unexpected HTTP status {response.status}: {url}")
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 401:
            raise MendeleyAPIError(
                "Mendeley Data REST API requires an OAuth2/OIDC access token. "
                "Set MENDELEY_ACCESS_TOKEN in this PowerShell session, or use the "
                "public OAI-PMH harvesting route; anonymous REST access is not supported."
            ) from exc
        raise MendeleyAPIError(f"HTTP {exc.code} while requesting {url}") from exc
    except (URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MendeleyAPIError(f"Could not retrieve valid JSON from {url}: {exc}") from exc


def inspect_dataset(dataset_id: str, version: int) -> dict[str, Any]:
    """Retrieve dataset metadata and all public file metadata for one fixed version."""
    query = urlencode({"version": version})
    dataset_url = f"{API_ROOT}/{dataset_id}?{query}"
    files_url = (
        f"https://api.data.mendeley.com/datasets/publics/{dataset_id}/files"
        f"?{query}&$start=0&$limit=500"
    )
    metadata = _get_json(dataset_url)
    files_payload = _get_json(files_url)

    if not isinstance(metadata, dict):
        raise MendeleyAPIError(f"Dataset metadata is not a JSON object: {dataset_id}")
    files = files_payload.get("files", files_payload) if isinstance(files_payload, dict) else files_payload
    if not isinstance(files, list):
        raise MendeleyAPIError(f"File inventory is not a JSON list: {dataset_id}")

    normalized_files: list[dict[str, Any]] = []
    for item in files:
        if not isinstance(item, dict):
            continue
        details = item.get("content_details") or {}
        normalized_files.append(
            {
                "id": item.get("id"),
                "filename": item.get("filename"),
                "description": item.get("description"),
                "size_bytes": details.get("size", item.get("size")),
                "sha256": details.get("sha256_hash"),
                "content_type": details.get("content_type"),
                "status": item.get("status"),
                "download_url_available": bool(details.get("download_url")),
            }
        )

    return {
        "dataset_id": dataset_id,
        "requested_version": version,
        "metadata": metadata,
        "files": normalized_files,
        "file_count": len(normalized_files),
        "total_size_bytes": sum(
            item["size_bytes"] for item in normalized_files
            if isinstance(item.get("size_bytes"), int)
        ),
        "api_endpoints": {"metadata": dataset_url, "files": files_url},
    }


def build_inventory() -> dict[str, Any]:
    """Inspect the two pinned public dataset versions."""
    records: dict[str, Any] = {}
    for modality, (dataset_id, version) in SOURCES.items():
        records[modality] = inspect_dataset(dataset_id, version)
    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "Mendeley Data public API",
        "records": records,
        "limitations": [
            "Metadata inventory only; no dataset bytes were downloaded.",
            "File hashes are reported only when supplied by Mendeley.",
            "Cross-dataset acquisition pairing and synchronization are not inferred.",
            "Inspect filenames, descriptions, labels, units and file contents before feature extraction.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect pinned Mehran UET Mendeley Data versions without downloading files."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/mendeley_inventory.json"),
        help="JSON inventory destination (default: outputs/mendeley_inventory.json)",
    )
    args = parser.parse_args()

    try:
        inventory = build_inventory()
    except MendeleyAPIError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Inventory written: {args.output}")
    for modality, record in inventory["records"].items():
        print(
            f"{modality}: {record['file_count']} files, "
            f"{record['total_size_bytes']} bytes "
            f"(dataset {record['dataset_id']} v{record['requested_version']})"
        )
    print("No dataset files were downloaded. Pairing remains UNVERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
