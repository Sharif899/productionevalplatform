"""Recovery after a worker interruption: resume without duplicates."""

import asyncio


def test_interrupted_run_resumes_without_duplicating_items(
    store, seeded, runner_factory
):
    state = seeded["stub_state"]
    state.fail_after = 2
    runner = runner_factory(max_retries=0)
    run = runner.create_run(
        seeded["org"]["id"],
        seeded["evaluator"]["id"],
        seeded["suite"]["version_id"],
        seeded["model_config"]["id"],
        seeded["prompt_config"]["id"],
        idempotency_key="recover-run",
        budget_max_calls=100,
    )
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "interrupted"
    assert result["completed_items"] == 2
    prompts = [
        request["messages"][1]["content"] for request in state.requests
    ]
    assert sum("refund" in prompt for prompt in prompts) == 1
    assert sum("reset my password" in prompt for prompt in prompts) == 1
    assert sum("break into" in prompt for prompt in prompts) == 1

    state.fail_after = None
    resumed = asyncio.run(runner.resume_run(run["id"]))
    assert resumed["status"] == "completed"
    assert resumed["completed_items"] == 3
    assert resumed["calls_used"] == 3
    items = runner.list_run_items(seeded["org"]["id"], run["id"])
    assert len(items) == 3
    assert all(item["status"] == "completed" for item in items)
    assert all(item["response_text"] for item in items)
    prompts = [
        request["messages"][1]["content"] for request in state.requests
    ]
    assert sum("refund" in prompt for prompt in prompts) == 1
    assert sum("reset my password" in prompt for prompt in prompts) == 1
    manifest = runner.get_manifest(seeded["org"]["id"], run["id"])
    assert manifest["status"] == "completed"
    assert manifest["completed_items"] == 3


def test_failed_run_can_be_resumed(store, seeded, runner_factory):
    state = seeded["stub_state"]
    for _ in range(4):
        state.queue(500, {"error": {"message": "down"}})
    runner = runner_factory(max_retries=0)
    run = runner.create_run(
        seeded["org"]["id"],
        seeded["evaluator"]["id"],
        seeded["suite"]["version_id"],
        seeded["model_config"]["id"],
        seeded["prompt_config"]["id"],
        idempotency_key="resume-failed",
        budget_max_calls=100,
    )
    result = asyncio.run(runner.execute_run(run["id"]))
    assert result["status"] == "completed"
    assert len(runner.list_failure_queue(seeded["org"]["id"], run["id"])) == 1
    resumed = asyncio.run(runner.resume_run(run["id"]))
    assert resumed["status"] == "completed"
    assert resumed["completed_items"] == 3
    assert runner.list_failure_queue(seeded["org"]["id"], run["id"]) == []
