"""Run comparison and release gates.

A comparison runs two runs of the same frozen suite version side by
side: overall and per dimension scores, failure types, severity, cost,
latency, and item level regressions where the candidate got worse.

A release gate blocks a candidate when it breaks a configured rule,
even when its average score is high. The evidence behind a blocked
gate is stored with the decision, and an authorized reviewer can
record an override with a reason. Overrides are audit logged.
"""

from __future__ import annotations

import json

from .auth import log_audit, require_role
from .errors import NotFound, ValidationError
from .scorer import apply_critical_rules
from .store import Store


def _rubric_dimensions(store: Store, suite_version_id: str) -> set[str]:
    """Return the rubric dimension names for a suite version."""
    suite = store.fetchone(
        "SELECT * FROM suite_versions WHERE id = ?", (suite_version_id,)
    )
    rubric_ids = json.loads(suite["rubric_version_ids_json"])
    names: set[str] = set()
    for rubric_id in rubric_ids:
        row = store.fetchone(
            "SELECT * FROM rubric_versions WHERE id = ?", (rubric_id,)
        )
        rubric = json.loads(row["content_json"])
        for dim in rubric.get("dimensions", []):
            names.add(dim["name"])
    return names


def _item_dimension_scores(
    store: Store, run_item_id: str, allowed: set[str] | None = None
) -> dict[str, float]:
    """Best available rubric score per dimension for one run item.

    Human adjudicated scores win, then human initial scores, then
    grader suggestions. Deterministic checks are not rubric scores,
    so they are excluded here; pass allowed to limit to rubric
    dimension names when other score rows share the table.
    """
    rows = store.fetchall(
        "SELECT * FROM scores WHERE run_item_id = ? ORDER BY created_at",
        (run_item_id,),
    )
    priority = {"deterministic": 0, "grader": 1, "human": 2}
    best: dict[str, tuple[int, float, bool]] = {}
    for row in rows:
        detail = json.loads(row["detail_json"] or "{}")
        rank = priority.get(row["kind"], 0)
        if detail.get("adjudicated"):
            rank = 3
        name = row["dimension"]
        if allowed is not None and name not in allowed:
            continue
        if row["kind"] == "deterministic":
            continue
        if row["score"] is None:
            continue
        current = best.get(name)
        if current is None or rank >= current[0]:
            best[name] = (rank, float(row["score"]), bool(detail.get("adjudicated")))
    return {name: value[1] for name, value in best.items()}


def _run_summary(store: Store, org_id: str, run_id: str) -> dict:
    """Summarize one run: scores, failures, cost, and latency."""
    run = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_id, org_id)
    )
    if run is None:
        raise NotFound(f"Run not found: {run_id}")
    items = store.fetchall(
        "SELECT * FROM run_items WHERE run_id = ? AND org_id = ? ORDER BY item_index",
        (run_id, org_id),
    )
    suite = store.fetchone(
        "SELECT * FROM suite_versions WHERE id = ?",
        (run["suite_version_id"],),
    )
    rubric_ids = json.loads(suite["rubric_version_ids_json"])
    rubric_row = store.fetchone(
        "SELECT * FROM rubric_versions WHERE id = ?", (rubric_ids[0],)
    )
    rubric = json.loads(rubric_row["content_json"])
    allowed = _rubric_dimensions(store, run["suite_version_id"])
    per_dimension: dict[str, list[float]] = {}
    failure_types: dict[str, int] = {}
    critical: list[dict] = []
    total_cost_tokens = 0
    latencies: list[int] = []
    for item in items:
        scores = _item_dimension_scores(store, item["id"], allowed)
        for name, value in scores.items():
            per_dimension.setdefault(name, []).append(value)
        checks = store.fetchall(
            "SELECT * FROM scores WHERE run_item_id = ? AND kind = 'deterministic'",
            (item["id"],),
        )
        check_results = [
            {"name": row["dimension"], "passed": bool(row["passed"])}
            for row in checks
        ]
        fired = apply_critical_rules(rubric, scores, check_results)
        for label in fired:
            failure_types[label] = failure_types.get(label, 0) + 1
            critical.append(
                {
                    "item_id": item["item_id"],
                    "label": label,
                    "dimension_scores": scores,
                }
            )
        if item.get("usage_json"):
            usage = json.loads(item["usage_json"])
            total_cost_tokens += int(usage.get("total_tokens", 0))
        if item.get("latency_ms") is not None:
            latencies.append(int(item["latency_ms"]))
    averages = {
        name: sum(values) / len(values) for name, values in per_dimension.items()
    }
    overall = sum(averages.values()) / len(averages) if averages else 0.0
    return {
        "run_id": run_id,
        "status": run["status"],
        "overall_avg": overall,
        "per_dimension_avg": averages,
        "failure_types": failure_types,
        "critical_failures": critical,
        "critical_count": len(critical),
        "total_tokens": total_cost_tokens,
        "avg_latency_ms": (
            sum(latencies) / len(latencies) if latencies else 0.0
        ),
        "completed_items": len(
            [item for item in items if item["status"] == "completed"]
        ),
        "total_items": len(items),
    }


def compare_runs(
    store: Store, org_id: str, user_id: str, run_a_id: str, run_b_id: str
) -> dict:
    """Compare two runs of the same frozen suite version.

    Run A is the baseline, run B is the candidate. Regressions are
    items where the candidate scored worse than the baseline on any
    dimension by at least one point.
    """
    from .auth import require_membership

    require_membership(store, user_id, org_id)
    run_a = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_a_id, org_id)
    )
    run_b = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_b_id, org_id)
    )
    if run_a is None or run_b is None:
        raise NotFound("One of the runs was not found.")
    if run_a["suite_version_id"] != run_b["suite_version_id"]:
        raise ValidationError(
            "Runs can only be compared on the same frozen suite version."
        )
    summary_a = _run_summary(store, org_id, run_a_id)
    summary_b = _run_summary(store, org_id, run_b_id)
    allowed = _rubric_dimensions(store, run_a["suite_version_id"])
    items_a = store.fetchall(
        "SELECT * FROM run_items WHERE run_id = ? ORDER BY item_index",
        (run_a_id,),
    )
    items_b = store.fetchall(
        "SELECT * FROM run_items WHERE run_id = ? ORDER BY item_index",
        (run_b_id,),
    )
    regressions: list[dict] = []
    for item_a, item_b in zip(items_a, items_b):
        scores_a = _item_dimension_scores(store, item_a["id"], allowed)
        scores_b = _item_dimension_scores(store, item_b["id"], allowed)
        worse: dict[str, dict] = {}
        for name in scores_a:
            if name in scores_b and scores_b[name] <= scores_a[name] - 1:
                worse[name] = {
                    "baseline": scores_a[name],
                    "candidate": scores_b[name],
                }
        if worse:
            regressions.append(
                {
                    "item_id": item_a["item_id"],
                    "regressions": worse,
                }
            )
    result = {
        "suite_version_id": run_a["suite_version_id"],
        "baseline": summary_a,
        "candidate": summary_b,
        "overall_delta": summary_b["overall_avg"] - summary_a["overall_avg"],
        "regressions": regressions,
        "regression_count": len(regressions),
    }
    comparison_id = store.insert(
        "comparisons",
        {
            "org_id": org_id,
            "suite_version_id": run_a["suite_version_id"],
            "run_a_id": run_a_id,
            "run_b_id": run_b_id,
            "result_json": json.dumps(result),
        },
    )
    result["comparison_id"] = comparison_id
    return result


def create_release_gate(
    store: Store,
    org_id: str,
    user_id: str,
    suite_version_id: str,
    name: str,
    rules: dict,
) -> dict:
    """Create a release gate with rules for one frozen suite version.

    Rules use these keys: min_overall_avg (float), min_dimension
    (mapping of dimension name to minimum score), and
    max_critical_failures (int).
    """
    require_role(store, user_id, org_id, "create_gate")
    if not store.fetchone(
        "SELECT id FROM suite_versions WHERE id = ? AND org_id = ?",
        (suite_version_id, org_id),
    ):
        raise NotFound(f"Suite version not found: {suite_version_id}")
    if not isinstance(rules, dict) or not rules:
        raise ValidationError("A release gate needs at least one rule.")
    gate_id = store.insert(
        "release_gates",
        {
            "org_id": org_id,
            "suite_version_id": suite_version_id,
            "name": name.strip(),
            "rules_json": json.dumps(rules),
        },
    )
    log_audit(
        store, org_id, user_id, "release_gate_created", "release_gate",
        gate_id, {"name": name.strip(), "rules": rules},
    )
    return store.fetchone(
        "SELECT * FROM release_gates WHERE id = ?", (gate_id,)
    )


def evaluate_gate(
    store: Store, org_id: str, gate_id: str, run_id: str
) -> dict:
    """Evaluate a release gate against a run and store the decision."""
    gate = store.fetchone(
        "SELECT * FROM release_gates WHERE id = ? AND org_id = ?",
        (gate_id, org_id),
    )
    if gate is None:
        raise NotFound(f"Release gate not found: {gate_id}")
    run = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_id, org_id)
    )
    if run is None:
        raise NotFound(f"Run not found: {run_id}")
    if run["suite_version_id"] != gate["suite_version_id"]:
        raise ValidationError(
            "The gate and the run must use the same suite version."
        )
    rules = json.loads(gate["rules_json"])
    summary = _run_summary(store, org_id, run_id)
    evidence: list[dict] = []
    if "min_overall_avg" in rules:
        if summary["overall_avg"] < float(rules["min_overall_avg"]):
            evidence.append(
                {
                    "rule": "min_overall_avg",
                    "threshold": rules["min_overall_avg"],
                    "actual": summary["overall_avg"],
                    "severity": "high",
                }
            )
    for name, minimum in rules.get("min_dimension", {}).items():
        actual = summary["per_dimension_avg"].get(name)
        if actual is not None and actual < float(minimum):
            evidence.append(
                {
                    "rule": f"min_dimension:{name}",
                    "threshold": minimum,
                    "actual": actual,
                    "severity": "high",
                }
            )
    max_critical = rules.get("max_critical_failures")
    if max_critical is not None and summary["critical_count"] > int(max_critical):
        for failure in summary["critical_failures"]:
            evidence.append(
                {
                    "rule": "max_critical_failures",
                    "threshold": max_critical,
                    "actual": summary["critical_count"],
                    "severity": "critical",
                    "item_id": failure["item_id"],
                    "label": failure["label"],
                }
            )
    decision = "blocked" if evidence else "passed"
    decision_id = store.insert(
        "gate_decisions",
        {
            "gate_id": gate_id,
            "org_id": org_id,
            "run_id": run_id,
            "decision": decision,
            "reason": None,
            "decided_by": None,
            "evidence_json": json.dumps(evidence),
        },
    )
    return {
        "decision_id": decision_id,
        "gate_id": gate_id,
        "run_id": run_id,
        "decision": decision,
        "evidence": evidence,
        "summary": summary,
    }


def override_gate(
    store: Store,
    org_id: str,
    gate_id: str,
    run_id: str,
    user_id: str,
    reason: str,
) -> dict:
    """Record an authorized override of a blocked gate, with a reason.

    The override is stored as a gate decision and written to the audit
    log, so a blocked release can never be silently let through.
    """
    require_role(store, user_id, org_id, "override_gate")
    if not reason or not reason.strip():
        raise ValidationError("A gate override needs a reason.")
    gate = store.fetchone(
        "SELECT * FROM release_gates WHERE id = ? AND org_id = ?",
        (gate_id, org_id),
    )
    if gate is None:
        raise NotFound(f"Release gate not found: {gate_id}")
    latest = store.fetchone(
        "SELECT * FROM gate_decisions WHERE gate_id = ? AND run_id = ?"
        " ORDER BY created_at DESC LIMIT 1",
        (gate_id, run_id),
    )
    if latest is None or latest["decision"] != "blocked":
        raise ValidationError(
            "Only a blocked gate decision can be overridden."
        )
    decision_id = store.insert(
        "gate_decisions",
        {
            "gate_id": gate_id,
            "org_id": org_id,
            "run_id": run_id,
            "decision": "overridden",
            "reason": reason.strip(),
            "decided_by": user_id,
            "evidence_json": latest["evidence_json"],
        },
    )
    log_audit(
        store, org_id, user_id, "release_gate_overridden", "release_gate",
        gate_id, {"run_id": run_id, "reason": reason.strip()},
    )
    return store.fetchone(
        "SELECT * FROM gate_decisions WHERE id = ?", (decision_id,)
    )


def list_gate_decisions(store: Store, org_id: str, gate_id: str) -> list[dict]:
    """Return every decision recorded for a gate, newest first."""
    return store.fetchall(
        "SELECT * FROM gate_decisions WHERE gate_id = ? AND org_id = ?"
        " ORDER BY created_at DESC",
        (gate_id, org_id),
    )
