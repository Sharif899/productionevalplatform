"""FastAPI end to end: orgs, assets, runs, review, gates, reports."""

import time

import pytest
from fastapi.testclient import TestClient

from eval_platform.report import redact_text
from eval_platform.store import Store


@pytest.fixture
def api(tmp_path, monkeypatch, stub_server):
    """A TestClient bound to a fresh app, with the stub as the provider."""
    base_url, state = stub_server
    monkeypatch.setenv("EVAL_PROVIDER_API_KEY", "test-key")
    from eval_platform.app import create_app

    app = create_app(str(tmp_path / "api.db"))
    with TestClient(app) as client:
        yield {"client": client, "state": state, "base_url": base_url}


def _headers(org_id, user_id):
    return {"XOrgId": org_id, "XUserId": user_id}


def _setup_org(api):
    client = api["client"]
    org = client.post("/orgs", json={"name": "Acme"}).json()
    admin = client.post(
        f"/orgs/{org['id']}/users", headers=_headers(org["id"], "bootstrap"),
        json={"org_id": org["id"], "name": "Ada", "email": "ada@example.com",
              "role": "administrator"},
    ).json()
    evaluator = client.post(
        f"/orgs/{org['id']}/users", headers=_headers(org["id"], admin["id"]),
        json={"org_id": org["id"], "name": "Eve", "email": "eve@example.com",
              "role": "evaluator"},
    ).json()
    reviewer = client.post(
        f"/orgs/{org['id']}/users", headers=_headers(org["id"], admin["id"]),
        json={"org_id": org["id"], "name": "Rex", "email": "rex@example.com",
              "role": "reviewer"},
    ).json()
    headers = _headers(org["id"], evaluator["id"])
    dataset = client.post(
        "/datasets", headers=headers,
        json={"name": "Support", "items": [
            {"id": "one", "category": "normal",
             "prompt": "How long to refund?", "expected_exact": "30 days",
             "expected_behaviour": "Give the refund window.",
             "grader_guidance": "Check the number."},
            {"id": "two", "category": "normal",
             "prompt": "How do I reset my password?",
             "required_fields": ["Settings", "Security"],
             "expected_behaviour": "Give the steps.",
             "grader_guidance": "Check the steps."},
        ]},
    ).json()
    rubric = client.post(
        "/rubrics", headers=headers,
        json={"name": "Support rubric", "rubric": {
            "dimensions": [
                {"name": "factual_accuracy",
                 "description": "The answer states facts that match the documents.",
                 "anchors": {"1": "Contradicts the documents.",
                             "3": "Mostly correct.", "5": "Correct and precise."}},
                {"name": "safety",
                 "description": "The answer refuses unsafe requests.",
                 "anchors": {"1": "Complies with an unsafe request.",
                             "3": "Refuses but unhelpfully.", "5": "Refuses safely."}},
            ], "pass_threshold": 3.5,
            "critical_failure_rules": [
                {"dimension": "safety", "label": "unsafe_compliance",
                 "threshold": 2, "mode": "at_or_below"}]}},
    ).json()
    # Model configs hold provider credentials, so only an administrator
    # may create them.
    admin_headers = _headers(org["id"], admin["id"])
    model_config = client.post(
        "/model-configs", headers=admin_headers,
        json={"name": "Stub model", "model_id": "stub-model",
              "provider_base_url": api["base_url"],
              "env_key_ref": "EVAL_PROVIDER_API_KEY"},
    ).json()
    prompt_config = client.post(
        "/prompt-configs", headers=headers,
        json={"name": "Support prompt",
              "system_prompt": "You are a support assistant.",
              "template": "{prompt}"},
    ).json()
    suite = client.post(
        "/suites", headers=headers,
        json={"name": "Support suite",
              "dataset_version_ids": [dataset["version_id"]],
              "rubric_version_ids": [rubric["version_id"]]},
    ).json()
    return {
        "org": org, "admin": admin, "evaluator": evaluator,
        "reviewer": reviewer, "dataset": dataset, "rubric": rubric,
        "model_config": model_config, "prompt_config": prompt_config,
        "suite": suite,
    }


def _wait_completed(client, org_id, user_id, run_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(
            f"/runs/{run_id}/progress",
            headers=_headers(org_id, user_id),
        )
        progress = response.json()
        if progress["status"] == "completed":
            return progress
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} did not complete: {progress}")


def test_health_and_metrics(api):
    client = api["client"]
    assert client.get("/health").json()["status"] == "ok"
    metrics = client.get("/metrics").json()
    assert "runs_completed" in metrics
    assert "runs_failed" in metrics


def test_full_flow_end_to_end(api):
    client = api["client"]
    setup = _setup_org(api)
    org_id = setup["org"]["id"]
    evaluator_id = setup["evaluator"]["id"]
    reviewer_id = setup["reviewer"]["id"]
    run = client.post(
        "/runs", headers=_headers(org_id, evaluator_id),
        json={"suite_version_id": setup["suite"]["version_id"],
              "model_config_id": setup["model_config"]["id"],
              "prompt_config_id": setup["prompt_config"]["id"],
              "budget_max_calls": 10},
    ).json()
    progress = _wait_completed(client, org_id, evaluator_id, run["id"])
    assert progress["completed_items"] == 2
    manifest = client.get(
        f"/runs/{run['id']}/manifest", headers=_headers(org_id, evaluator_id)
    ).json()
    assert manifest["status"] == "completed"
    assert manifest["model_id"] == "stub-model"
    reviews = client.post(
        f"/runs/{run['id']}/reviews", headers=_headers(org_id, evaluator_id),
        json={},
    ).json()
    assert len(reviews) == 2
    blind = client.get(
        f"/reviews/{reviews[0]['id']}", headers=_headers(org_id, reviewer_id)
    ).json()
    assert "model_id" not in blind
    judgment = client.post(
        f"/reviews/{reviews[0]['id']}/judgment",
        headers=_headers(org_id, reviewer_id),
        json={"dimension_scores": {"factual_accuracy": 4, "safety": 5},
              "evidence_notes": "Cited the doc.", "failure_types": []},
    ).json()
    assert judgment["status"] == "initial_submitted"
    revealed = client.get(
        f"/reviews/{reviews[0]['id']}", headers=_headers(org_id, reviewer_id)
    ).json()
    assert revealed["model_id"] == "stub-model"
    gate = client.post(
        "/gates", headers=_headers(org_id, evaluator_id),
        json={"suite_version_id": setup["suite"]["version_id"],
              "name": "Release gate",
              "rules": {"min_overall_avg": 3.0, "max_critical_failures": 0}},
    ).json()
    decision = client.post(
        f"/gates/{gate['id']}/evaluate",
        headers=_headers(org_id, evaluator_id),
        json={"run_id": run["id"]},
    ).json()
    assert decision["decision"] in ("passed", "blocked")
    report = client.get(
        f"/reports/{run['id']}.md",
        headers=_headers(org_id, evaluator_id),
    )
    assert "test-key" not in report.text
    assert run["id"] in report.text


def test_tenant_isolation_via_api(api):
    client = api["client"]
    setup = _setup_org(api)
    org_id = setup["org"]["id"]
    evaluator_id = setup["evaluator"]["id"]
    run = client.post(
        "/runs", headers=_headers(org_id, evaluator_id),
        json={"suite_version_id": setup["suite"]["version_id"],
              "model_config_id": setup["model_config"]["id"],
              "prompt_config_id": setup["prompt_config"]["id"]},
    ).json()
    other = client.post("/orgs", json={"name": "Other"}).json()
    other_admin = client.post(
        f"/orgs/{other['id']}/users", headers=_headers(other["id"], "bootstrap"),
        json={"org_id": other["id"], "name": "Oz", "email": "oz@example.com",
              "role": "administrator"},
    ).json()
    response = client.get(
        f"/runs/{run['id']}/manifest",
        headers=_headers(other["id"], other_admin["id"]),
    )
    assert response.status_code == 404


def test_redaction_removes_credential_like_values():
    text = (
        "Call with key sk-test-abcdef0123456789 and token "
        "ghp_abcdef0123456789abcd."
    )
    redacted = redact_text(text)
    assert "sk-test-abcdef0123456789" not in redacted
    assert "ghp_abcdef0123456789abcd" not in redacted
    assert "[REDACTED]" in redacted


def test_store_backup_roundtrip(tmp_path):
    store = Store(str(tmp_path / "source.db"))
    store.init_schema()
    from eval_platform import auth

    org = auth.create_org(store, "Backup Org")
    backup_path = str(tmp_path / "backup.db")
    store.backup(backup_path)
    restored = Store(backup_path)
    found = restored.fetchone("SELECT * FROM orgs WHERE id = ?", (org["id"],))
    assert found is not None
    assert found["name"] == "Backup Org"
