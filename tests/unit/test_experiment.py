"""Tests for grouped load-transfer evaluation and provenance."""

import pandas as pd
import pytest

from p03.experiment import leave_one_group_out


def _frame() -> pd.DataFrame:
    # Each load contains two independent acquisitions, one per severity class.
    # Thus every outer training partition retains both classes.
    return pd.DataFrame({
        "rms": [0.1, 0.9, 0.2, 0.8, 0.15, 0.85],
        "kurtosis": [1.0, 3.0, 1.1, 3.1, 1.2, 3.2],
        "severity": ["healthy", "severe", "healthy", "severe", "healthy", "severe"],
        "load_w": [100, 100, 200, 200, 300, 300],
        "acquisition_id": ["a", "b", "c", "d", "e", "f"],
    })


def test_grouped_evaluation_holds_out_entire_groups_and_weights_acquisitions() -> None:
    result = leave_one_group_out(
        _frame(), ["rms", "kurtosis"], "severity", "load_w", "extra_trees", 42
    )
    assert result["split"] == "leave_one_group_out"
    assert set(result["groups_evaluated"]) == {100, 200, 300}
    assert result["n_acquisitions"] == 6
    assert result["primary_unit"] == "acquisition_majority_vote"


def test_coral_is_applied_only_as_unlabeled_target_adaptation() -> None:
    result = leave_one_group_out(
        _frame(), ["rms", "kurtosis"], "severity", "load_w", "extra_trees", 42,
        adaptation="coral",
    )
    assert result["domain_adaptation"] == "coral"
    assert result["adaptation_semantics"] == "transductive_unlabeled_target_features"


def test_reject_single_group() -> None:
    frame = pd.DataFrame({
        "x": [1, 2], "y": [0, 1], "group": [1, 1], "acquisition_id": ["a", "b"]
    })
    with pytest.raises(ValueError):
        leave_one_group_out(frame, ["x"], "y", "group", "extra_trees", 42)


def test_reject_inconsistent_labels_within_acquisition() -> None:
    frame = _frame()
    # Make rows 0 and 1 belong to the same acquisition but retain
    # their conflicting healthy/severe labels.
    frame.loc[1, "acquisition_id"] = frame.loc[0, "acquisition_id"]
    with pytest.raises(ValueError):
        leave_one_group_out(frame, ["rms"], "severity", "load_w", "extra_trees", 42)


def test_acquisition_ids_are_scoped_to_load_group() -> None:
    frame = _frame()
    frame["acquisition_id"] = ["same", "a", "same", "b", "same", "c"]
    result = leave_one_group_out(
        frame, ["rms", "kurtosis"], "severity", "load_w", "extra_trees", 42
    )
    # "same" identifies three distinct acquisitions because its identity is
    # scoped by load_w; the other IDs a, b and c are three more acquisitions.
    assert result["n_acquisitions"] == 6
    repeated = [
        item for item in result["acquisition_predictions"]
        if item["acquisition_id"] == "same"
    ]
    assert {item["group"] for item in repeated} == {100, 200, 300}
