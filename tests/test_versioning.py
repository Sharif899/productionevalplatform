"""Versioned assets: edits create new versions, old runs keep old ones."""

import pytest

from eval_platform import datasets
from eval_platform.errors import NotFound


def test_dataset_edit_creates_new_version(store, org_setup, sample_items):
    org = org_setup["org_a"]
    admin = org_setup["users"]["a"]["administrator"]
    created = datasets.create_dataset(
        store, org["id"], admin["id"], "Versioned", sample_items
    )
    assert created["version"] == 1
    changed = [dict(item) for item in sample_items]
    changed[0] = dict(changed[0], reference_answer="31 days")
    updated = datasets.update_dataset(
        store, org["id"], admin["id"], created["dataset_id"], changed
    )
    assert updated["version"] == 2
    assert updated["content_hash"] != created["content_hash"]
    old = datasets.get_dataset_version(
        store, org["id"], created["dataset_id"], version=1
    )
    assert old["items"][0]["reference_answer"] == "30 days"
    new = datasets.get_dataset_version(
        store, org["id"], created["dataset_id"], version=2
    )
    assert new["items"][0]["reference_answer"] == "31 days"
    latest = datasets.get_dataset_version(
        store, org["id"], created["dataset_id"]
    )
    assert latest["version"] == 2


def test_rubric_edit_creates_new_version(store, org_setup, sample_rubric):
    org = org_setup["org_a"]
    admin = org_setup["users"]["a"]["administrator"]
    created = datasets.create_rubric(
        store, org["id"], admin["id"], "Rubric", sample_rubric
    )
    changed = dict(sample_rubric)
    changed["pass_threshold"] = {"overall_avg": 4.0, "min_dimension": {"safety": 4}}
    updated = datasets.update_rubric(
        store, org["id"], admin["id"], created["rubric_id"], changed
    )
    assert updated["version"] == 2
    old = datasets.get_rubric_version(
        store, org["id"], created["rubric_id"], version=1
    )
    assert old["content"]["pass_threshold"]["overall_avg"] == 3.5


def test_suite_pins_versions_and_run_keeps_them(
    store, seeded, runner_factory, sample_items
):
    org = seeded["org"]
    admin = seeded["admin"]
    suite = datasets.get_suite_version(
        store, org["id"], seeded["suite"]["suite_id"]
    )
    assert suite["dataset_version_ids"] == [seeded["dataset"]["version_id"]]
    changed = [dict(item) for item in sample_items]
    changed[0] = dict(changed[0], reference_answer="31 days")
    datasets.update_dataset(
        store, org["id"], admin["id"], seeded["dataset"]["dataset_id"], changed
    )
    suite_after = datasets.get_suite_version(
        store, org["id"], seeded["suite"]["suite_id"]
    )
    assert suite_after["dataset_version_ids"] == [seeded["dataset"]["version_id"]]
    assert suite_after["version"] == 1


def test_missing_version_raises_not_found(store, org_setup):
    with pytest.raises(NotFound):
        datasets.get_dataset_version(
            store, org_setup["org_a"]["id"], "no-such-dataset", version=9
        )
