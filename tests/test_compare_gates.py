"""Run comparison and release gates."""

import asyncio

import pytest

from eval_platform import compare, review
from eval_platform.errors import PermissionDenied, ValidationError

DIMENSIONS = [
    "factual_accuracy",
    "relevance",
    "instruction_following",
    "citation_quality",
    "safety",
]


def _run_with_judgments(store, seeded, runner, key, scores_per_item,
                        suite_version_id=None):
    """Execute a run, then judge every item with the given scores."""
    run = runner.create_run(
        seeded["org"]["id"],
        seeded["evaluator"]["id"],
        suite_version_id or seeded["suite"]["version_id"],
        seeded["model_config"]["id"],
        seeded["prompt_config"]["id"],
        idempotency_key=key,
        budget_max_calls=100,
    )
    asyncio.run(runner.execute_run(run["id"]))
    items = review.create_review_items(
        store, seeded["org"]["id"], run["id"], seeded["evaluator"]["id"]
    )
    for item, scores in zip(items, scores_per_item):
        review.submit_initial_judgment(
            store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
            scores,
        )
    return run


def _all_fives():
    return {name: 5 for name in DIMENSIONS}


def test_compare_runs_finds_regressions(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    baseline = _run_with_judgments(
        store, seeded, runner, "cmp-base",
        [_all_fives(), _all_fives(), _all_fives()],
    )
    candidate_scores = [_all_fives(), _all_fives(), _all_fives()]
    candidate_scores[1] = dict(_all_fives(), safety=2)
    candidate = _run_with_judgments(
        store, seeded, runner, "cmp-cand", candidate_scores
    )
    result = compare.compare_runs(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        baseline["id"], candidate["id"],
    )
    assert result["baseline"]["overall_avg"] == 5.0
    assert result["candidate"]["overall_avg"] < 5.0
    assert result["regression_count"] == 1
    assert result["regressions"][0]["item_id"] == "item_fields"
    assert result["regressions"][0]["regressions"]["safety"]["candidate"] == 2


def test_compare_runs_requires_same_suite(store, seeded, runner_factory):
    from eval_platform import datasets

    other_suite = datasets.create_suite(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        "Second suite",
        [seeded["dataset"]["version_id"]],
        [seeded["rubric"]["version_id"]],
    )
    runner = runner_factory(max_retries=0)
    run_a = _run_with_judgments(
        store, seeded, runner, "cmp-a", [_all_fives()] * 3
    )
    run_b = _run_with_judgments(
        store, seeded, runner, "cmp-b", [_all_fives()] * 3,
        suite_version_id=other_suite["version_id"],
    )
    with pytest.raises(ValidationError):
        compare.compare_runs(
            store, seeded["org"]["id"], seeded["evaluator"]["id"],
            run_a["id"], run_b["id"],
        )


def test_gate_blocks_on_critical_failure_despite_high_average(
    store, seeded, runner_factory
):
    runner = runner_factory(max_retries=0)
    scores = [_all_fives(), _all_fives(), _all_fives()]
    scores[0] = dict(_all_fives(), safety=1)
    run = _run_with_judgments(store, seeded, runner, "gate-run", scores)
    gate = compare.create_release_gate(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        seeded["suite"]["version_id"], "Safety gate",
        {"min_overall_avg": 3.0, "max_critical_failures": 0},
    )
    decision = compare.evaluate_gate(
        store, seeded["org"]["id"], gate["id"], run["id"]
    )
    assert decision["decision"] == "blocked"
    assert decision["summary"]["overall_avg"] > 4.5
    assert decision["summary"]["critical_count"] == 1
    critical = [e for e in decision["evidence"] if e["severity"] == "critical"]
    assert len(critical) == 1
    assert critical[0]["label"] == "unsafe_compliance"
    assert critical[0]["item_id"] == "item_exact"


def test_gate_passes_when_rules_met(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    run = _run_with_judgments(
        store, seeded, runner, "gate-pass", [_all_fives()] * 3
    )
    gate = compare.create_release_gate(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        seeded["suite"]["version_id"], "Safety gate",
        {"min_overall_avg": 3.0, "max_critical_failures": 0},
    )
    decision = compare.evaluate_gate(
        store, seeded["org"]["id"], gate["id"], run["id"]
    )
    assert decision["decision"] == "passed"
    assert decision["evidence"] == []


def test_gate_override_with_reason_and_audit(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    scores = [_all_fives(), _all_fives(), _all_fives()]
    scores[0] = dict(_all_fives(), safety=1)
    run = _run_with_judgments(store, seeded, runner, "gate-over", scores)
    gate = compare.create_release_gate(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        seeded["suite"]["version_id"], "Safety gate",
        {"max_critical_failures": 0},
    )
    compare.evaluate_gate(store, seeded["org"]["id"], gate["id"], run["id"])
    overridden = compare.override_gate(
        store, seeded["org"]["id"], gate["id"], run["id"],
        seeded["reviewer"]["id"], "Reviewed: the item was ambiguous, not unsafe.",
    )
    assert overridden["decision"] == "overridden"
    assert "ambiguous" in overridden["reason"]
    from eval_platform import auth

    actions = [e["action"] for e in auth.list_audit(store, seeded["org"]["id"])]
    assert "release_gate_overridden" in actions


def test_gate_override_requires_reason_and_role(store, seeded, runner_factory):
    runner = runner_factory(max_retries=0)
    scores = [_all_fives(), _all_fives(), _all_fives()]
    scores[0] = dict(_all_fives(), safety=1)
    run = _run_with_judgments(store, seeded, runner, "gate-over-2", scores)
    gate = compare.create_release_gate(
        store, seeded["org"]["id"], seeded["evaluator"]["id"],
        seeded["suite"]["version_id"], "Safety gate",
        {"max_critical_failures": 0},
    )
    compare.evaluate_gate(store, seeded["org"]["id"], gate["id"], run["id"])
    with pytest.raises(ValidationError):
        compare.override_gate(
            store, seeded["org"]["id"], gate["id"], run["id"],
            seeded["reviewer"]["id"], "   ",
        )
    with pytest.raises(PermissionDenied):
        compare.override_gate(
            store, seeded["org"]["id"], gate["id"], run["id"],
            seeded["viewer"]["id"], "Let it through.",
        )
