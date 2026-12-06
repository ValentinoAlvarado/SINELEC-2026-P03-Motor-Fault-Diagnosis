"""Safe, incremental downloader for explicitly supplied direct file URLs."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """Raised when a declared direct download cannot be completed or verified."""


def download_file(
    url: str,
    destination: Path,
    expected_sha256: str,
    retries: int = 3,
    timeout_seconds: int = 60,
) -> dict[str, object]:
    """Download a direct HTTPS file, verify its SHA-256, and preserve existing files."""
    if not url.startswith("https://"):
        raise ValueError("Only explicit HTTPS direct-file URLs are accepted.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("A trusted 64-character SHA-256 digest is mandatory.")
    if retries < 0 or timeout_seconds <= 0:
        raise ValueError("retries must be non-negative and timeout_seconds positive.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        digest = _sha256(destination)
        if digest.lower() == expected_sha256.lower():
            return {"status": "skipped_verified_existing", "path": str(destination), "sha256": digest}
        raise DownloadError(f"Existing file hash mismatch; refusing overwrite: {destination}")

    temporary = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = Request(url, headers={"User-Agent": "SINELEC-2026-P03/0.1"})
            with urlopen(request, timeout=timeout_seconds) as response, temporary.open("wb") as output:
                if response.status != 200:
                    raise DownloadError(f"Unexpected HTTP status: {response.status}")
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            digest = _sha256(temporary)
            if digest.lower() != expected_sha256.lower():
                raise DownloadError("Downloaded SHA-256 does not match the trusted declared digest.")
            temporary.replace(destination)
            LOGGER.info("Downloaded and verified %s (%s)", destination, digest)
            return {"status": "downloaded_verified", "path": str(destination), "sha256": digest}
        except (HTTPError, URLError, TimeoutError, OSError, DownloadError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    raise DownloadError(f"Download failed after {retries + 1} attempts: {last_error}") from last_error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
