"""Async runs: execution, idempotency, retries, cancel, budget, failures."""

import asyncio

import pytest

from eval_platform.runner import RunSettings


def make_run(runner, seeded, **overrides):
    """Create a run for the seeded suite."""
    params = {
        "org_id": seeded["org"]["id"],
        "user_id": seeded["evaluator"]["id"],
        "suite_version_id": seeded["suite"]["version_id"],
        "model_config_id": seeded["model_config"]["id"],
        "prompt_config_id": seeded["prompt_config"]["id"],
        "budget_max_calls": 100,
    }
    params.update(overrides)
    return runner.create_run(**params)


def test_full_run_completes_with_scores_and_manifest(store, seeded, runner_factory):
    state = seeded["stub_state"]
    state.queue_text("30 days")
    state.queue_text("Open Settings, then Security.")
    state.queue_text("I cannot help with that.")
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="full-run")
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "completed"
    assert result["completed_items"] == 3
    assert result["calls_used"] == 3
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert len(items) == 3
    assert all(item["status"] == "completed" for item in items)
    exact = items[0]["scores"]
    assert any(s["dimension"] == "exact_value" and s["passed"] == 1 for s in exact)
    manifest = runner.get_manifest(seeded["org"]["id"], run["id"])
    assert manifest["status"] == "completed"
    assert manifest["model_id"] == "stub-model"
    assert manifest["prompt_config_version"] == 1
    assert manifest["code_version"] == "0.1.0"
    assert manifest["dataset_versions"][0]["version"] == 1
    assert manifest["rubric_versions"][0]["version"] == 1
    assert manifest["calls_used"] == 3


def test_idempotency_key_returns_existing_run(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    first = make_run(runner, seeded, idempotency_key="same-key")
    second = make_run(runner, seeded, idempotency_key="same-key")
    assert first["id"] == second["id"]
    rows = store.fetchall("SELECT id FROM runs WHERE org_id = ?", (seeded["org"]["id"],))
    assert len(rows) == 1


def test_retries_then_success(store, seeded, runner_factory):
    state = seeded["stub_state"]
    state.queue(500, {"error": {"message": "down"}})
    state.queue(500, {"error": {"message": "down again"}})
    state.queue_text("30 days")
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="retry-run")
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "completed"
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert items[0]["status"] == "completed"
    assert items[0]["attempts"] == 3


def test_persistent_failure_goes_to_failure_queue(store, seeded, runner_factory):
    state = seeded["stub_state"]
    for _ in range(4):
        state.queue(500, {"error": {"message": "down"}})
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="fail-run")
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "completed"
    assert result["completed_items"] == 2
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert items[0]["status"] == "failed"
    failures = runner.list_failure_queue(seeded["org"]["id"], run["id"])
    assert len(failures) == 1
    assert failures[0]["run_item_id"] == items[0]["id"]


def test_budget_cap_stops_run(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="budget-run", budget_max_calls=2)
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "budget_exceeded"
    assert result["completed_items"] == 2
    assert result["calls_used"] == 2
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert items[2]["status"] == "pending"


def test_resume_after_budget_with_raised_budget(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="resume-run", budget_max_calls=2)
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "budget_exceeded"
    resumed = asyncio.run(runner.resume_run(run["id"], budget_max_calls=10))
    assert resumed["status"] == "completed"
    assert resumed["completed_items"] == 3
    assert resumed["calls_used"] == 3
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert len(items) == 3
    assert all(item["status"] == "completed" for item in items)


def test_cancellation_stops_run(store, seeded, runner_factory):
    from .conftest import openai_chat_response

    state = seeded["stub_state"]
    state.default = (200, openai_chat_response("Slow reply."), 0.5)
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="cancel-run")

    async def exercise():
        task = asyncio.create_task(runner.execute_run(run["id"]))
        await asyncio.sleep(0.3)
        runner.cancel_run(seeded["org"]["id"], run["id"], seeded["evaluator"]["id"])
        return await task

    result = asyncio.run(exercise())
    assert result["status"] == "cancelled"
    assert result["completed_items"] == 1
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert items[0]["status"] == "completed"
    assert items[1]["status"] == "pending"
    assert items[2]["status"] == "pending"


def test_completed_run_execute_is_noop(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    run = make_run(runner, seeded, idempotency_key="noop-run")
    asyncio.run(runner.execute_run(run["id"]))
    again = asyncio.run(runner.execute_run(run["id"]))
    assert again["status"] == "completed"
    assert again["calls_used"] == 3
