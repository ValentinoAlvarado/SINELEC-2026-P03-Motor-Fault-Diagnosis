"""Immutable file inventory, SHA-256 integrity, and dataset audit."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file SHA-256 digest without loading the whole file into memory."""
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_dataset(root: Path, output_path: Path | None = None) -> dict[str, Any]:
    """Inventory files recursively, recording sizes and hashes without modifying sources."""
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    entries: list[dict[str, Any]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = path.stat()
        entries.append({
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": stat.st_size,
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_name": root.name,
        "file_count": len(entries),
        "total_bytes": sum(item["size_bytes"] for item in entries),
        "files": entries,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite inventory: {output_path}")
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Inventoried %d files under %s", len(entries), root)
    return manifest


def verify_inventory(root: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify every file in a prior inventory and report missing or changed files."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for item in manifest.get("files", []):
        path = root / item["relative_path"]
        if not path.is_file():
            mismatches.append(item["relative_path"] + ":missing")
        elif path.stat().st_size != item["size_bytes"] or sha256_file(path) != item["sha256"]:
            mismatches.append(item["relative_path"] + ":changed")
    return {"valid": not mismatches, "mismatches": mismatches, "checked": len(manifest.get("files", []))}
