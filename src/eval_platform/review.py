"""Blind human review with adjudication and an append only history.

Model identity is hidden from reviewers until they submit their
initial judgment. A review item never exposes the model id while its
status is pending. After the initial judgment, the identity is shown
so the reviewer can see what they judged.

Every review action appends an event to the history. Events are never
edited or deleted. Human judgments are stored as scores of kind
human; LLM grader suggestions are stored as kind grader and never
override a human judgment.
"""

from __future__ import annotations

import json

from .auth import log_audit, require_role
from .errors import NotFound, ValidationError
from .scorer import suggest_rubric_scores
from .store import Store, now_iso

REVIEW_STATUSES = (
    "pending",
    "initial_submitted",
    "adjudication_requested",
    "adjudicated",
)


def create_review_items(
    store: Store, org_id: str, run_id: str, user_id: str
) -> list[dict]:
    """Create one review item per completed run item of a run."""
    require_role(store, user_id, org_id, "submit_judgment")
    run = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_id, org_id)
    )
    if run is None:
        raise NotFound(f"Run not found: {run_id}")
    model_config = store.fetchone(
        "SELECT * FROM model_configs WHERE id = ?", (run["model_config_id"],)
    )
    created: list[dict] = []
    items = store.fetchall(
        "SELECT * FROM run_items WHERE run_id = ? AND org_id = ?"
        " AND status = 'completed' ORDER BY item_index",
        (run_id, org_id),
    )
    for item in items:
        existing = store.fetchone(
            "SELECT * FROM reviews WHERE run_item_id = ?", (item["id"],)
        )
        if existing:
            created.append(existing)
            continue
        review_id = store.insert(
            "reviews",
            {
                "run_item_id": item["id"],
                "org_id": org_id,
                "reviewer_user_id": None,
                "model_id": model_config["model_id"],
                "status": "pending",
            },
        )
        created.append(
            store.fetchone("SELECT * FROM reviews WHERE id = ?", (review_id,))
        )
    return created


def get_review_item(
    store: Store, org_id: str, review_id: str, user_id: str
) -> dict:
    """Return a review item with its response and scores.

    The model id is omitted while the review is still pending, which
    is what keeps the initial review blind.
    """
    from .auth import require_membership

    require_membership(store, user_id, org_id)
    review = store.fetchone(
        "SELECT * FROM reviews WHERE id = ? AND org_id = ?",
        (review_id, org_id),
    )
    if review is None:
        raise NotFound(f"Review not found: {review_id}")
    item = store.fetchone(
        "SELECT * FROM run_items WHERE id = ?", (review["run_item_id"],)
    )
    scores = store.fetchall(
        "SELECT * FROM scores WHERE run_item_id = ? ORDER BY created_at",
        (item["id"],),
    )
    result = {
        "review_id": review["id"],
        "run_item_id": item["id"],
        "item_id": item["item_id"],
        "status": review["status"],
        "response_text": item["response_text"],
        "scores": scores,
        "history": review_history(store, org_id, review_id),
    }
    if review["status"] != "pending":
        result["model_id"] = review["model_id"]
    return result


def _add_event(
    store: Store,
    org_id: str,
    review_id: str,
    actor_user_id: str | None,
    event_type: str,
    payload: dict,
) -> dict:
    """Append one event to a review history."""
    event_id = store.insert(
        "review_events",
        {
            "review_id": review_id,
            "org_id": org_id,
            "actor_user_id": actor_user_id,
            "event_type": event_type,
            "payload_json": json.dumps(payload),
        },
    )
    return store.fetchone(
        "SELECT * FROM review_events WHERE id = ?", (event_id,)
    )


def review_history(store: Store, org_id: str, review_id: str) -> list[dict]:
    """Return the full append only history of a review."""
    return store.fetchall(
        "SELECT * FROM review_events WHERE review_id = ? AND org_id = ?"
        " ORDER BY created_at",
        (review_id, org_id),
    )


def submit_initial_judgment(
    store: Store,
    org_id: str,
    review_id: str,
    reviewer_user_id: str,
    dimension_scores: dict[str, float],
    evidence_notes: str = "",
    failure_types: list[str] | None = None,
) -> dict:
    """Submit the initial human judgment for a review item.

    Scores one rubric dimension at a time, with evidence notes and
    failure type labels. Once submitted, the model identity is
    revealed for this review.
    """
    require_role(store, reviewer_user_id, org_id, "submit_judgment")
    review = store.fetchone(
        "SELECT * FROM reviews WHERE id = ? AND org_id = ?",
        (review_id, org_id),
    )
    if review is None:
        raise NotFound(f"Review not found: {review_id}")
    if review["status"] != "pending":
        raise ValidationError("The initial judgment was already submitted.")
    if not dimension_scores:
        raise ValidationError("At least one dimension score is required.")
    for name, score in dimension_scores.items():
        if not 1 <= float(score) <= 5:
            raise ValidationError(f"Score for {name} must be between 1 and 5.")
        store.insert(
            "scores",
            {
                "run_item_id": review["run_item_id"],
                "org_id": org_id,
                "kind": "human",
                "dimension": name,
                "score": float(score),
                "passed": None,
                "detail_json": json.dumps(
                    {"review_id": review_id, "initial": True}
                ),
            },
        )
    _add_event(
        store,
        org_id,
        review_id,
        reviewer_user_id,
        "initial_judgment",
        {
            "dimension_scores": dimension_scores,
            "evidence_notes": evidence_notes,
            "failure_types": failure_types or [],
        },
    )
    store.update(
        "reviews",
        review_id,
        {"status": "initial_submitted", "reviewer_user_id": reviewer_user_id},
    )
    log_audit(
        store, org_id, reviewer_user_id, "review_judgment", "review", review_id,
        {"dimension_scores": dimension_scores},
    )
    return store.fetchone("SELECT * FROM reviews WHERE id = ?", (review_id,))


def request_adjudication(
    store: Store, org_id: str, review_id: str, user_id: str, reason: str
) -> dict:
    """Ask for a second look at a review that already has a judgment."""
    require_role(store, user_id, org_id, "request_adjudication")
    review = store.fetchone(
        "SELECT * FROM reviews WHERE id = ? AND org_id = ?",
        (review_id, org_id),
    )
    if review is None:
        raise NotFound(f"Review not found: {review_id}")
    if review["status"] != "initial_submitted":
        raise ValidationError(
            "Adjudication needs an initial judgment first."
        )
    if not reason or not reason.strip():
        raise ValidationError("An adjudication request needs a reason.")
    _add_event(
        store, org_id, review_id, user_id, "adjudication_requested",
        {"reason": reason.strip()},
    )
    store.update("reviews", review_id, {"status": "adjudication_requested"})
    return store.fetchone("SELECT * FROM reviews WHERE id = ?", (review_id,))


def adjudicate(
    store: Store,
    org_id: str,
    review_id: str,
    adjudicator_user_id: str,
    final_scores: dict[str, float],
    notes: str = "",
) -> dict:
    """Record the final adjudicated scores for a review."""
    require_role(store, adjudicator_user_id, org_id, "adjudicate")
    review = store.fetchone(
        "SELECT * FROM reviews WHERE id = ? AND org_id = ?",
        (review_id, org_id),
    )
    if review is None:
        raise NotFound(f"Review not found: {review_id}")
    if review["status"] != "adjudication_requested":
        raise ValidationError(
            "Adjudication needs an open adjudication request first."
        )
    if not final_scores:
        raise ValidationError("Adjudicated scores are required.")
    for name, score in final_scores.items():
        if not 1 <= float(score) <= 5:
            raise ValidationError(f"Score for {name} must be between 1 and 5.")
        store.insert(
            "scores",
            {
                "run_item_id": review["run_item_id"],
                "org_id": org_id,
                "kind": "human",
                "dimension": name,
                "score": float(score),
                "passed": None,
                "detail_json": json.dumps(
                    {"review_id": review_id, "adjudicated": True}
                ),
            },
        )
    _add_event(
        store,
        org_id,
        review_id,
        adjudicator_user_id,
        "adjudicated",
        {"final_scores": final_scores, "notes": notes},
    )
    store.update("reviews", review_id, {"status": "adjudicated"})
    log_audit(
        store, org_id, adjudicator_user_id, "review_adjudicated", "review",
        review_id, {"final_scores": final_scores},
    )
    return store.fetchone("SELECT * FROM reviews WHERE id = ?", (review_id,))


async def add_grader_suggestions(
    store: Store, client, org_id: str, review_id: str
) -> dict[str, int]:
    """Ask the provider to suggest rubric scores for a review item.

    Suggestions are stored as kind grader, next to the human scores,
    and never change a human judgment. The run item's rubric is taken
    from the first rubric version pinned by the run's suite.
    """
    review = store.fetchone(
        "SELECT * FROM reviews WHERE id = ? AND org_id = ?",
        (review_id, org_id),
    )
    if review is None:
        raise NotFound(f"Review not found: {review_id}")
    item = store.fetchone(
        "SELECT * FROM run_items WHERE id = ?", (review["run_item_id"],)
    )
    run = store.fetchone("SELECT * FROM runs WHERE id = ?", (item["run_id"],))
    suite = store.fetchone(
        "SELECT * FROM suite_versions WHERE id = ?",
        (run["suite_version_id"],),
    )
    rubric_ids = json.loads(suite["rubric_version_ids_json"])
    rubric_row = store.fetchone(
        "SELECT * FROM rubric_versions WHERE id = ?", (rubric_ids[0],)
    )
    rubric = json.loads(rubric_row["content_json"])
    dataset_row = store.fetchone(
        "SELECT * FROM dataset_versions WHERE dataset_id = ? AND version = ?",
        (item["dataset_id"], item["dataset_version"]),
    )
    dataset_item = None
    for candidate in json.loads(dataset_row["content_json"]):
        if str(candidate.get("id")) == item["item_id"]:
            dataset_item = candidate
            break
    if dataset_item is None:
        raise NotFound(f"Dataset item not found: {item['item_id']}")
    suggestions = await suggest_rubric_scores(
        client, rubric, dataset_item, item["response_text"] or ""
    )
    for name, score in suggestions.items():
        store.insert(
            "scores",
            {
                "run_item_id": item["id"],
                "org_id": org_id,
                "kind": "grader",
                "dimension": name,
                "score": float(score),
                "passed": None,
                "detail_json": json.dumps(
                    {"review_id": review_id, "suggestion": True}
                ),
            },
        )
    return suggestions
