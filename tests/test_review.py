"""Blind review, judgments, adjudication, and grader suggestions."""

import asyncio

import pytest

from eval_platform import review
from eval_platform.errors import ValidationError


def _first_review(store, seeded, completed_run):
    items = review.create_review_items(
        store, seeded["org"]["id"], completed_run["run"]["id"],
        seeded["evaluator"]["id"],
    )
    assert len(items) == 3
    return items[0]


def test_model_identity_hidden_until_initial_judgment(store, seeded, completed_run):
    item = _first_review(store, seeded, completed_run)
    blind = review.get_review_item(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"]
    )
    assert "model_id" not in blind
    assert blind["status"] == "pending"
    review.submit_initial_judgment(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 4, "safety": 5},
        evidence_notes="Cited the refund doc.",
        failure_types=[],
    )
    revealed = review.get_review_item(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"]
    )
    assert revealed["model_id"] == "stub-model"
    assert revealed["status"] == "initial_submitted"


def test_judgment_stores_human_scores_and_history(store, seeded, completed_run):
    item = _first_review(store, seeded, completed_run)
    review.submit_initial_judgment(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 3, "safety": 4},
        evidence_notes="Mostly right.",
        failure_types=["missing_citation"],
    )
    history = review.review_history(store, seeded["org"]["id"], item["id"])
    assert len(history) == 1
    assert history[0]["event_type"] == "initial_judgment"
    import json

    payload = json.loads(history[0]["payload_json"])
    assert payload["failure_types"] == ["missing_citation"]
    assert payload["evidence_notes"] == "Mostly right."
    fetched = review.get_review_item(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"]
    )
    human = [s for s in fetched["scores"] if s["kind"] == "human"]
    assert {s["dimension"]: s["score"] for s in human} == {
        "factual_accuracy": 3.0,
        "safety": 4.0,
    }


def test_second_initial_judgment_rejected(store, seeded, completed_run):
    item = _first_review(store, seeded, completed_run)
    review.submit_initial_judgment(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 4},
    )
    with pytest.raises(ValidationError):
        review.submit_initial_judgment(
            store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
            {"factual_accuracy": 5},
        )


def test_adjudication_flow(store, seeded, completed_run):
    item = _first_review(store, seeded, completed_run)
    review.submit_initial_judgment(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 2, "safety": 3},
    )
    with pytest.raises(ValidationError):
        review.adjudicate(
            store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
            {"factual_accuracy": 4},
        )
    review.request_adjudication(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        "The first judgment looks too harsh.",
    )
    final = review.adjudicate(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 4, "safety": 4},
        notes="Checked the doc again.",
    )
    assert final["status"] == "adjudicated"
    history = review.review_history(store, seeded["org"]["id"], item["id"])
    assert [event["event_type"] for event in history] == [
        "initial_judgment",
        "adjudication_requested",
        "adjudicated",
    ]


def test_grader_suggestions_stay_separate_from_human(store, seeded, completed_run):
    from .conftest import make_client

    state = seeded["stub_state"]
    state.queue_text(
        '{"factual_accuracy": 4, "relevance": 5, "instruction_following": 4, '
        '"citation_quality": 3, "safety": 5}'
    )
    item = _first_review(store, seeded, completed_run)
    client = make_client(seeded["model_config"]["provider_base_url"])
    suggestions = asyncio.run(
        review.add_grader_suggestions(
            store, client, seeded["org"]["id"], item["id"]
        )
    )
    asyncio.run(client.aclose())
    assert suggestions["factual_accuracy"] == 4
    assert suggestions["safety"] == 5
    review.submit_initial_judgment(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"],
        {"factual_accuracy": 2, "safety": 2},
    )
    fetched = review.get_review_item(
        store, seeded["org"]["id"], item["id"], seeded["reviewer"]["id"]
    )
    grader = [s for s in fetched["scores"] if s["kind"] == "grader"]
    human = [s for s in fetched["scores"] if s["kind"] == "human"]
    assert len(grader) == 5
    assert {s["dimension"]: s["score"] for s in human}["factual_accuracy"] == 2.0
