"""SQLite persistence for the evaluation platform.

The store owns the schema and small generic helpers. Domain modules use
it; they never open the database file themselves. Every tenant owned
table carries an ``org_id`` column and every domain query filters on it,
which is what enforces tenant isolation.

Secrets are never stored here. Model configs store only a provider base
URL, a model ID, and the name of the environment variable that holds the
API key.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS orgs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    email TEXT NOT NULL,
    display_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(org_id, email)
);
CREATE TABLE IF NOT EXISTS memberships (
    user_id TEXT NOT NULL REFERENCES users(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, org_id)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    actor_user_id TEXT,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_versions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    content_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(dataset_id, version)
);
CREATE TABLE IF NOT EXISTS rubrics (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rubric_versions (
    id TEXT PRIMARY KEY,
    rubric_id TEXT NOT NULL REFERENCES rubrics(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    content_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(rubric_id, version)
);
CREATE TABLE IF NOT EXISTS model_configs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL,
    provider_base_url TEXT NOT NULL,
    model_id TEXT NOT NULL,
    env_key_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_configs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    template TEXT NOT NULL,
    system_prompt TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(id, version)
);
CREATE TABLE IF NOT EXISTS suites (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suite_versions (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL REFERENCES suites(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    version INTEGER NOT NULL,
    dataset_version_ids_json TEXT NOT NULL,
    rubric_version_ids_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(suite_id, version)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    suite_version_id TEXT NOT NULL REFERENCES suite_versions(id),
    model_config_id TEXT NOT NULL REFERENCES model_configs(id),
    prompt_config_id TEXT NOT NULL REFERENCES prompt_configs(id),
    prompt_config_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT,
    budget_max_calls INTEGER NOT NULL,
    calls_used INTEGER NOT NULL DEFAULT 0,
    total_items INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    settings_json TEXT NOT NULL DEFAULT '{}',
    manifest_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    UNIQUE(org_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS run_items (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    item_index INTEGER NOT NULL,
    item_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    response_text TEXT,
    usage_json TEXT,
    latency_ms INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, item_index)
);
CREATE TABLE IF NOT EXISTS scores (
    id TEXT PRIMARY KEY,
    run_item_id TEXT NOT NULL REFERENCES run_items(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    kind TEXT NOT NULL,
    dimension TEXT NOT NULL,
    score REAL,
    passed INTEGER,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS failure_queue (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    run_item_id TEXT NOT NULL REFERENCES run_items(id),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    run_item_id TEXT NOT NULL REFERENCES run_items(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    reviewer_user_id TEXT,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_events (
    id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL REFERENCES reviews(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    actor_user_id TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS comparisons (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    suite_version_id TEXT NOT NULL REFERENCES suite_versions(id),
    run_a_id TEXT NOT NULL REFERENCES runs(id),
    run_b_id TEXT NOT NULL REFERENCES runs(id),
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS release_gates (
    id TEXT PRIMARY KEY,
    org_id TEXT NOT NULL REFERENCES orgs(id),
    suite_version_id TEXT NOT NULL REFERENCES suite_versions(id),
    name TEXT NOT NULL,
    rules_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gate_decisions (
    id TEXT PRIMARY KEY,
    gate_id TEXT NOT NULL REFERENCES release_gates(id),
    org_id TEXT NOT NULL REFERENCES orgs(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    decision TEXT NOT NULL,
    reason TEXT,
    decided_by TEXT,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
"""


def new_id() -> str:
    """Return a new random identifier."""
    return uuid.uuid4().hex


def now_iso() -> str:
    """Return the current UTC time as an ISO string."""
    return datetime.now(timezone.utc).isoformat()


def content_hash(payload: object) -> str:
    """Return the SHA256 hash of a canonical JSON encoding of payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Store:
    """A thin wrapper around a SQLite database file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False because the web server may serve a
        # request from a different thread than the one that created
        # the store. Access stays sequential: one worker loop owns
        # the connection at a time.
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")

    def backup(self, destination: str | Path) -> None:
        """Write a consistent copy of the database to destination.

        Uses the SQLite online backup API, so the copy is valid even
        while the database is open.
        """
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(str(destination))
        try:
            self.conn.backup(target)
        finally:
            target.close()

    def init_schema(self) -> None:
        """Create every table if it does not exist yet."""
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self.conn.close()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Run a statement and commit."""
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def fetchone(self, sql: str, params: tuple = ()) -> dict | None:
        """Return one row as a dict, or None."""
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def fetchall(self, sql: str, params: tuple = ()) -> list[dict]:
        """Return all rows as dicts."""
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def insert(self, table: str, fields: dict) -> str:
        """Insert a row, generating an id and created_at when absent.

        Join tables without id or created_at columns, such as
        memberships, are inserted as given and return an empty id.
        """
        row = dict(fields)
        columns = {
            info["name"]
            for info in self.conn.execute(
                f"PRAGMA table_info({table})"
            ).fetchall()
        }
        if "id" in columns:
            row.setdefault("id", new_id())
        if "created_at" in columns:
            row.setdefault("created_at", now_iso())
        columns_sql = ", ".join(row.keys())
        placeholders = ", ".join("?" for _ in row)
        self.conn.execute(
            f"INSERT INTO {table} ({columns_sql}) VALUES ({placeholders})",
            tuple(row.values()),
        )
        self.conn.commit()
        return row.get("id", "")

    def update(self, table: str, row_id: str, fields: dict) -> None:
        """Update a row by id."""
        assignments = ", ".join(f"{key} = ?" for key in fields)
        self.conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?",
            tuple(fields.values()) + (row_id,),
        )
        self.conn.commit()
