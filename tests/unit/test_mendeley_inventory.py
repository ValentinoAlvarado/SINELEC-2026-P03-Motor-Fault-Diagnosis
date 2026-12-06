"""Tests for the read-only Mendeley metadata inventory command."""

from scripts import inspect_mendeley_datasets as inspector


def test_inspect_dataset_normalizes_file_metadata(monkeypatch) -> None:
    payloads = iter(
        [
            {"id": "dataset-id", "version": 2, "name": "Example"},
            [
                {
                    "id": "file-id",
                    "filename": "vibration.csv",
                    "size": 123,
                    "content_details": {
                        "size": 120,
                        "sha256_hash": "a" * 64,
                        "content_type": "text/csv",
                        "download_url": "https://temporary.example/file",
                    },
                }
            ],
        ]
    )
    monkeypatch.setattr(inspector, "_get_json", lambda _url: next(payloads))

    result = inspector.inspect_dataset("dataset-id", 2)

    assert result["metadata"]["name"] == "Example"
    assert result["file_count"] == 1
    assert result["total_size_bytes"] == 120
    assert result["files"][0]["sha256"] == "a" * 64
    assert result["files"][0]["download_url_available"] is True


def test_inspect_dataset_rejects_non_list_file_inventory(monkeypatch) -> None:
    payloads = iter([{"id": "dataset-id"}, {"unexpected": "shape"}])
    monkeypatch.setattr(inspector, "_get_json", lambda _url: next(payloads))

    try:
        inspector.inspect_dataset("dataset-id", 1)
    except inspector.MendeleyAPIError as exc:
        assert "not a JSON list" in str(exc)
    else:
        raise AssertionError("Malformed file inventory must be rejected")
