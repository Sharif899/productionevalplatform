"""Markdown and JSON report export with secret redaction.

Reports never contain credentials. Every secret value taken from the
environment is replaced with [REDACTED], any Bearer token in the text
is replaced too, and common credential shapes such as OpenAI style
keys and GitHub personal access tokens are replaced as well. Reports
are built from stored run data, so they can be regenerated at any time.
"""

from __future__ import annotations

import json
import os
import re

from .errors import NotFound
from .store import Store

_BEARER_PATTERN = re.compile(r"Bearer\s+[A-Za-z0-9._]+")
# Credential shapes seen in the wild. The replacement keeps the text
# readable while removing the secret itself.
_CREDENTIAL_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
]


def collect_secrets_from_env() -> list[str]:
    """Return the values of environment variables that look secret."""
    secrets: list[str] = []
    for key, value in os.environ.items():
        upper = key.upper()
        if any(token in upper for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            if value:
                secrets.append(value)
    return secrets


def redact_text(text: str, secrets: list[str] | None = None) -> str:
    """Replace secret values and bearer tokens in text."""
    redacted = text
    for secret in secrets or collect_secrets_from_env():
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _BEARER_PATTERN.sub("Bearer [REDACTED]", redacted)
    for pattern in _CREDENTIAL_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def export_run_json(store: Store, org_id: str, run_id: str) -> dict:
    """Export one run as a JSON ready dict, with secrets redacted."""
    run = store.fetchone(
        "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_id, org_id)
    )
    if run is None:
        raise NotFound(f"Run not found: {run_id}")
    items = store.fetchall(
        "SELECT * FROM run_items WHERE run_id = ? AND org_id = ?"
        " ORDER BY item_index",
        (run_id, org_id),
    )
    exported_items = []
    for item in items:
        scores = store.fetchall(
            "SELECT * FROM scores WHERE run_item_id = ? ORDER BY created_at",
            (item["id"],),
        )
        exported_items.append(
            {
                "item_id": item["item_id"],
                "status": item["status"],
                "attempts": item["attempts"],
                "response_text": item["response_text"],
                "usage": json.loads(item["usage_json"]) if item.get("usage_json") else {},
                "latency_ms": item["latency_ms"],
                "error": item["error"],
                "scores": [
                    {
                        "kind": row["kind"],
                        "dimension": row["dimension"],
                        "score": row["score"],
                        "passed": row["passed"],
                    }
                    for row in scores
                ],
            }
        )
    failures = store.fetchall(
        "SELECT * FROM failure_queue WHERE run_id = ? AND org_id = ?",
        (run_id, org_id),
    )
    manifest = json.loads(run["manifest_json"]) if run.get("manifest_json") else {}
    report = {
        "run_id": run["id"],
        "status": run["status"],
        "manifest": manifest,
        "items": exported_items,
        "failure_queue": [
            {"item_id": row["run_item_id"], "reason": row["reason"]}
            for row in failures
        ],
    }
    return json.loads(redact_text(json.dumps(report)))


def export_run_markdown(store: Store, org_id: str, run_id: str) -> str:
    """Export one run as a Markdown report, with secrets redacted."""
    data = export_run_json(store, org_id, run_id)
    manifest = data.get("manifest", {})
    lines = [
        f"# Evaluation run {data['run_id']}",
        "",
        f"Status: {data['status']}",
        f"Model: {manifest.get('model_id', 'unknown')}",
        f"Suite version: {manifest.get('suite_version_id', 'unknown')}",
        f"Code version: {manifest.get('code_version', 'unknown')}",
        f"Calls used: {manifest.get('calls_used', 0)} of "
        f"{manifest.get('budget_max_calls', 0)} budgeted",
        "",
        "## Items",
        "",
    ]
    for item in data["items"]:
        lines.append(f"### {item['item_id']} ({item['status']})")
        if item.get("response_text"):
            lines.append("")
            lines.append(item["response_text"])
        for score in item["scores"]:
            lines.append(
                f"- {score['kind']} {score['dimension']}: {score['score']}"
            )
        if item.get("error"):
            lines.append(f"- Error: {item['error']}")
        lines.append("")
    if data["failure_queue"]:
        lines.append("## Failure queue")
        lines.append("")
        for entry in data["failure_queue"]:
            lines.append(f"- {entry['item_id']}: {entry['reason']}")
        lines.append("")
    return redact_text("\n".join(lines))
