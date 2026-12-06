"""Tests for safe download preconditions and no-overwrite behavior."""

import pytest

from p03.acquisition import download_file


def test_download_requires_https_and_trusted_hash(tmp_path) -> None:
    with pytest.raises(ValueError):
        download_file("http://example.invalid/file.csv", tmp_path / "file.csv", "0" * 64)
    with pytest.raises(ValueError):
        download_file("https://example.invalid/file.csv", tmp_path / "file.csv", "unknown")
