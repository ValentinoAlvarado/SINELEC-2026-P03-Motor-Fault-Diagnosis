"""Integration-level import and public API smoke tests."""

from p03 import __version__
from p03.acquisition import download_file
from p03.data_audit import inventory_dataset
from p03.domain_adaptation import coral_align
from p03.experiment import leave_one_group_out
from p03.metrics import classification_metrics
from p03.schemas import validate_feature_table
from p03.signals import extract_features, segment_signal


def test_public_api_imports() -> None:
    assert __version__ == "0.1.0"
    assert all(callable(item) for item in (
        download_file, inventory_dataset, coral_align, leave_one_group_out,
        classification_metrics, validate_feature_table, extract_features, segment_signal,
    ))
