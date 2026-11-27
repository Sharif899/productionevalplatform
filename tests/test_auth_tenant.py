"""Tenant isolation, roles, and the audit log."""

import pytest

from eval_platform import auth, datasets
from eval_platform.errors import NotFound, PermissionDenied


def test_org_a_cannot_see_org_b_dataset(store, org_setup, sample_items):
    admin_a = org_setup["users"]["a"]["administrator"]
    admin_b = org_setup["users"]["b"]["administrator"]
    org_a = org_setup["org_a"]
    created = datasets.create_dataset(
        store, org_a["id"], admin_a["id"], "Private", sample_items
    )
    with pytest.raises(NotFound):
        datasets.get_dataset_version(
            store, org_setup["org_b"]["id"], created["dataset_id"]
        )
    with pytest.raises(NotFound):
        datasets.update_dataset(
            store, org_setup["org_b"]["id"], admin_b["id"],
            created["dataset_id"], sample_items,
        )


def test_viewer_cannot_create_dataset(store, org_setup, sample_items):
    org_a = org_setup["org_a"]
    viewer = org_setup["users"]["a"]["viewer"]
    with pytest.raises(PermissionDenied):
        datasets.create_dataset(
            store, org_a["id"], viewer["id"], "Nope", sample_items
        )


def test_non_member_cannot_act(store, org_setup, sample_items):
    org_a = org_setup["org_a"]
    outsider = org_setup["users"]["b"]["administrator"]
    with pytest.raises(PermissionDenied):
        datasets.create_dataset(
            store, org_a["id"], outsider["id"], "Nope", sample_items
        )


def test_role_change_is_admin_only_and_audited(store, org_setup):
    org_a = org_setup["org_a"]
    admin = org_setup["users"]["a"]["administrator"]
    evaluator = org_setup["users"]["a"]["evaluator"]
    reviewer = org_setup["users"]["a"]["reviewer"]
    with pytest.raises(PermissionDenied):
        auth.set_role(store, evaluator["id"], reviewer["id"], org_a["id"], "viewer")
    auth.set_role(store, admin["id"], reviewer["id"], org_a["id"], "viewer")
    assert auth.get_role(store, reviewer["id"], org_a["id"]) == "viewer"
    entries = auth.list_audit(store, org_a["id"])
    actions = [entry["action"] for entry in entries]
    assert "role_changed" in actions
    assert "user_created" in actions


def test_audit_log_is_scoped_to_org(store, org_setup):
    entries_b = auth.list_audit(store, org_setup["org_b"]["id"])
    assert all(entry["org_id"] == org_setup["org_b"]["id"] for entry in entries_b)
    entries_a = auth.list_audit(store, org_setup["org_a"]["id"])
    assert all(entry["org_id"] == org_setup["org_a"]["id"] for entry in entries_a)
