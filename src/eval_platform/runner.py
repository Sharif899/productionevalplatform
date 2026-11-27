"""Async evaluation runs.

The runner owns the job queue, progress, cancellation, timeouts,
retries, resume, idempotency, per run budgets, the failure queue, and
the run manifest. A large run never blocks the web request: the API
enqueues a run and workers execute it in the background, while tests
can call execute_run directly.

Resume rule: rerunning a job skips completed items, so a resumed run
never duplicates results. Idempotency rule: creating a run with an
idempotency key that already exists returns the existing run instead
of creating a second one.

A provider connection failure stops the whole run with status
interrupted, so an operator can resume it after the service recovers.
A per item failure after retries puts that item in the failure queue
and the run continues with the next item.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass

from . import __version__
from .auth import log_audit, require_role
from .datasets import get_model_config, get_prompt_config, resolve_suite_items
from .errors import NotFound, ProviderError, ValidationError
from .providers import ProviderClient, ProviderConfig
from .scorer import deterministic_checks
from .store import Store, now_iso

RUN_STATUSES = (
    "queued",
    "running",
    "completed",
    "cancelled",
    "failed",
    "budget_exceeded",
    "interrupted",
)

ITEM_STATUSES = ("pending", "running", "completed", "failed")


class _WorkerInterrupted(Exception):
    """Raised when a provider connection failure stops a run."""


@dataclass
class RunSettings:
    """Generation and execution settings for one run."""

    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 3
    item_timeout_s: float = 60.0

    def as_dict(self) -> dict:
        """Return the settings as a plain dict for the manifest."""
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_retries": self.max_retries,
            "item_timeout_s": self.item_timeout_s,
        }


def default_client_factory(model_config: dict) -> ProviderClient:
    """Build a provider client for a model config.

    The base URL and model ID come from the stored config. The API key
    comes from the environment variable named by env_key_ref, and is
    never stored in the database.
    """
    api_key = os.environ.get(model_config["env_key_ref"], "").strip()
    if not api_key:
        from .errors import ConfigurationError

        raise ConfigurationError(
            f"Environment variable {model_config['env_key_ref']} is not set. "
            "Live runs need a real API key."
        )
    config = ProviderConfig(
        base_url=model_config["provider_base_url"],
        api_key=api_key,
        model=model_config["model_id"],
        timeout_s=60.0,
    )
    return ProviderClient(config)


class Runner:
    """Executes evaluation runs against a provider client."""

    def __init__(
        self,
        store: Store,
        client_factory=default_client_factory,
        code_version: str = __version__,
    ) -> None:
        self.store = store
        self.client_factory = client_factory
        self.code_version = code_version
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []
        self.metrics: dict[str, int] = {
            "runs_started": 0,
            "runs_completed": 0,
            "runs_failed": 0,
            "provider_calls": 0,
            "provider_retries": 0,
        }

    def create_run(
        self,
        org_id: str,
        user_id: str,
        suite_version_id: str,
        model_config_id: str,
        prompt_config_id: str,
        idempotency_key: str | None = None,
        budget_max_calls: int = 100,
        settings: RunSettings | None = None,
    ) -> dict:
        """Create a run, or return the existing run for an idempotency key."""
        require_role(self.store, user_id, org_id, "create_run")
        if idempotency_key:
            existing = self.store.fetchone(
                "SELECT * FROM runs WHERE org_id = ? AND idempotency_key = ?",
                (org_id, idempotency_key),
            )
            if existing:
                return existing
        suite = self.store.fetchone(
            "SELECT * FROM suite_versions WHERE id = ? AND org_id = ?",
            (suite_version_id, org_id),
        )
        if suite is None:
            raise NotFound(f"Suite version not found: {suite_version_id}")
        model_config = get_model_config(self.store, org_id, model_config_id)
        prompt_config = get_prompt_config(self.store, org_id, prompt_config_id)
        items = resolve_suite_items(self.store, org_id, {
            "dataset_version_ids": json.loads(suite["dataset_version_ids_json"]),
            "rubric_version_ids": json.loads(suite["rubric_version_ids_json"]),
        })
        settings = settings or RunSettings()
        run_id = self.store.insert(
            "runs",
            {
                "org_id": org_id,
                "suite_version_id": suite_version_id,
                "model_config_id": model_config["id"],
                "prompt_config_id": prompt_config["id"],
                "prompt_config_version": prompt_config["version"],
                "status": "queued",
                "idempotency_key": idempotency_key,
                "budget_max_calls": budget_max_calls,
                "calls_used": 0,
                "total_items": len(items),
                "completed_items": 0,
                "settings_json": json.dumps(settings.as_dict()),
            },
        )
        log_audit(
            self.store, org_id, user_id, "run_created", "run", run_id,
            {"suite_version_id": suite_version_id, "total_items": len(items)},
        )
        return self.store.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))

    def get_run(self, org_id: str, run_id: str) -> dict:
        """Return a run for this organization, or raise NotFound."""
        row = self.store.fetchone(
            "SELECT * FROM runs WHERE id = ? AND org_id = ?", (run_id, org_id)
        )
        if row is None:
            raise NotFound(f"Run not found: {run_id}")
        return row

    def get_progress(self, org_id: str, run_id: str) -> dict:
        """Return progress counts for a run."""
        run = self.get_run(org_id, run_id)
        failed = self.store.fetchone(
            "SELECT COUNT(*) AS n FROM run_items WHERE run_id = ? AND status = 'failed'",
            (run_id,),
        )["n"]
        return {
            "run_id": run_id,
            "status": run["status"],
            "total_items": run["total_items"],
            "completed_items": run["completed_items"],
            "failed_items": failed,
            "calls_used": run["calls_used"],
            "budget_max_calls": run["budget_max_calls"],
        }

    def cancel_run(self, org_id: str, run_id: str, user_id: str) -> dict:
        """Mark a run cancelled. The worker stops before the next item."""
        require_role(self.store, user_id, org_id, "cancel_run")
        run = self.get_run(org_id, run_id)
        if run["status"] in ("completed", "cancelled"):
            return run
        self.store.update(
            "runs", run_id, {"status": "cancelled", "finished_at": now_iso()}
        )
        log_audit(
            self.store, org_id, user_id, "run_cancelled", "run", run_id, {}
        )
        return self.get_run(org_id, run_id)

    async def enqueue(self, run_id: str) -> None:
        """Put a run on the worker queue."""
        await self._queue.put(run_id)

    async def start_workers(self, count: int = 1) -> None:
        """Start background worker tasks that consume the queue."""
        for _ in range(count):
            self._workers.append(asyncio.create_task(self._worker_loop()))

    async def stop_workers(self) -> None:
        """Stop all background worker tasks."""
        for task in self._workers:
            task.cancel()
        for task in self._workers:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._workers = []

    async def _worker_loop(self) -> None:
        """Consume run ids from the queue until cancelled."""
        while True:
            run_id = await self._queue.get()
            try:
                await self.execute_run(run_id)
            except Exception:
                self.metrics["runs_failed"] += 1
            finally:
                self._queue.task_done()

    async def resume_run(
        self, run_id: str, budget_max_calls: int | None = None
    ) -> dict:
        """Resume an interrupted, failed, or budget stopped run.

        Completed items are skipped. Failed items are retried with a
        fresh attempt budget, and their failure queue entries are
        cleared when they succeed. A run that finished with items in
        the failure queue can also be resumed to retry those items.
        Pass budget_max_calls to raise the budget of a run that
        stopped on its budget.
        """
        run = self.store.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise NotFound(f"Run not found: {run_id}")
        failed_count = self.store.fetchone(
            "SELECT COUNT(*) AS n FROM run_items "
            "WHERE run_id = ? AND status = 'failed'",
            (run_id,),
        )["n"]
        if run["status"] == "completed" and failed_count == 0:
            return run
        if run["status"] not in (
            "interrupted",
            "failed",
            "budget_exceeded",
            "queued",
            "completed",
        ):
            raise ValidationError(
                f"Run in status {run['status']} cannot be resumed."
            )
        if budget_max_calls is not None:
            self.store.update(
                "runs", run_id, {"budget_max_calls": budget_max_calls}
            )
        self.store.execute(
            "UPDATE run_items SET status = 'pending', attempts = 0, error = NULL"
            " WHERE run_id = ? AND status = 'failed'",
            (run_id,),
        )
        self.store.execute(
            "DELETE FROM failure_queue WHERE run_id = ?",
            (run_id,),
        )
        self.store.update(
            "runs", run_id, {"status": "queued", "finished_at": None}
        )
        return await self.execute_run(run_id)

    async def execute_run(self, run_id: str) -> dict:
        """Execute one run to completion, or to a stop condition."""
        run = self.store.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if run is None:
            raise NotFound(f"Run not found: {run_id}")
        if run["status"] == "completed":
            return run
        org_id = run["org_id"]
        self.metrics["runs_started"] += 1
        self.store.update(
            "runs", run_id, {"status": "running", "started_at": now_iso()}
        )
        suite = self.store.fetchone(
            "SELECT * FROM suite_versions WHERE id = ?",
            (run["suite_version_id"],),
        )
        model_config = self.store.fetchone(
            "SELECT * FROM model_configs WHERE id = ?",
            (run["model_config_id"],),
        )
        prompt_config = self.store.fetchone(
            "SELECT * FROM prompt_configs WHERE id = ? AND version = ?",
            (run["prompt_config_id"], run["prompt_config_version"]),
        )
        items = resolve_suite_items(self.store, org_id, {
            "dataset_version_ids": json.loads(suite["dataset_version_ids_json"]),
            "rubric_version_ids": json.loads(suite["rubric_version_ids_json"]),
        })
        settings = RunSettings(**json.loads(run["settings_json"]))
        self._ensure_run_items(run, items)
        client = self.client_factory(model_config)
        try:
            await self._run_items(run, items, prompt_config, client, settings)
        except _WorkerInterrupted as exc:
            self.store.update(
                "runs",
                run_id,
                {"status": "interrupted", "error": str(exc), "finished_at": now_iso()},
            )
            self._write_manifest(run_id, "interrupted")
            return self.get_run(org_id, run_id)
        except Exception as exc:
            self.store.update(
                "runs",
                run_id,
                {"status": "failed", "error": str(exc), "finished_at": now_iso()},
            )
            self.metrics["runs_failed"] += 1
            self._write_manifest(run_id, "failed")
            return self.get_run(org_id, run_id)
        finally:
            await client.aclose()
        final = self.get_run(org_id, run_id)
        if final["status"] == "running":
            self.store.update(
                "runs",
                run_id,
                {"status": "completed", "finished_at": now_iso()},
            )
            self.metrics["runs_completed"] += 1
            self._write_manifest(run_id, "completed")
        elif final["status"] == "cancelled" and not final.get("manifest_json"):
            self._write_manifest(run_id, "cancelled")
        return self.get_run(org_id, run_id)

    def _ensure_run_items(self, run: dict, items: list[dict]) -> None:
        """Create a run item row for each suite item, once only."""
        for index, item in enumerate(items):
            existing = self.store.fetchone(
                "SELECT id FROM run_items WHERE run_id = ? AND item_index = ?",
                (run["id"], index),
            )
            if existing is None:
                self.store.insert(
                    "run_items",
                    {
                        "run_id": run["id"],
                        "org_id": run["org_id"],
                        "item_index": index,
                        "item_id": str(item.get("id", index)),
                        "dataset_id": item["_dataset_id"],
                        "dataset_version": item["_dataset_version"],
                        "status": "pending",
                        "attempts": 0,
                    },
                )

    async def _run_items(
        self,
        run: dict,
        items: list[dict],
        prompt_config: dict,
        client: ProviderClient,
        settings: RunSettings,
    ) -> None:
        """Process every pending item of a run in order."""
        run_id = run["id"]
        org_id = run["org_id"]
        for index, item in enumerate(items):
            current = self.store.fetchone(
                "SELECT status FROM runs WHERE id = ?", (run_id,)
            )
            if current["status"] != "running":
                return
            row = self.store.fetchone(
                "SELECT * FROM run_items WHERE run_id = ? AND item_index = ?",
                (run_id, index),
            )
            if row is None or row["status"] == "completed":
                continue
            fresh = self.get_run(org_id, run_id)
            if fresh["calls_used"] >= fresh["budget_max_calls"]:
                self.store.update(
                    "runs",
                    run_id,
                    {
                        "status": "budget_exceeded",
                        "error": "Per run model call budget reached.",
                        "finished_at": now_iso(),
                    },
                )
                self._write_manifest(run_id, "budget_exceeded")
                return
            await self._run_one_item(
                run, row, item, prompt_config, client, settings
            )

    async def _run_one_item(
        self,
        run: dict,
        row: dict,
        item: dict,
        prompt_config: dict,
        client: ProviderClient,
        settings: RunSettings,
    ) -> None:
        """Call the provider for one item, with retries, then score it."""
        run_id = run["id"]
        org_id = run["org_id"]
        messages = self._build_messages(prompt_config, item)
        attempts = 0
        last_error: Exception | None = None
        while attempts <= settings.max_retries:
            attempts += 1
            self.store.update(
                "run_items", row["id"], {"status": "running", "attempts": attempts}
            )
            fresh = self.get_run(org_id, run_id)
            if fresh["calls_used"] >= fresh["budget_max_calls"]:
                self.store.update(
                    "runs",
                    run_id,
                    {
                        "status": "budget_exceeded",
                        "error": "Per run model call budget reached.",
                        "finished_at": now_iso(),
                    },
                )
                self._write_manifest(run_id, "budget_exceeded")
                return
            started = time.monotonic()
            try:
                reply = await client.complete(
                    messages,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )
            except ProviderError as exc:
                last_error = exc
                if exc.kind == "connection":
                    raise _WorkerInterrupted(str(exc)) from exc
                self.metrics["provider_retries"] += 1
                if attempts > settings.max_retries:
                    break
                await asyncio.sleep(min(2.0 ** attempts, 10.0))
                continue
            latency_ms = int((time.monotonic() - started) * 1000)
            self.metrics["provider_calls"] += 1
            self.store.execute(
                "UPDATE runs SET calls_used = calls_used + 1 WHERE id = ?",
                (run_id,),
            )
            self.store.update(
                "run_items",
                row["id"],
                {
                    "status": "completed",
                    "response_text": reply.text,
                    "usage_json": json.dumps(reply.usage),
                    "latency_ms": latency_ms,
                    "error": None,
                },
            )
            self.store.execute(
                "UPDATE runs SET completed_items = completed_items + 1 WHERE id = ?",
                (run_id,),
            )
            for check in deterministic_checks(item, reply.text):
                self.store.insert(
                    "scores",
                    {
                        "run_item_id": row["id"],
                        "org_id": org_id,
                        "kind": "deterministic",
                        "dimension": check["name"],
                        "score": 1.0 if check["passed"] else 0.0,
                        "passed": 1 if check["passed"] else 0,
                        "detail_json": json.dumps({"detail": check["detail"]}),
                    },
                )
            return
        self.store.update(
            "run_items",
            row["id"],
            {"status": "failed", "error": str(last_error) if last_error else "unknown"},
        )
        self.store.insert(
            "failure_queue",
            {
                "run_id": run_id,
                "org_id": org_id,
                "run_item_id": row["id"],
                "reason": str(last_error) if last_error else "unknown",
            },
        )

    @staticmethod
    def _build_messages(prompt_config: dict, item: dict) -> list[dict]:
        """Render a prompt template for one item, with its system prompt."""
        system_prompt = (prompt_config.get("system_prompt") or "").strip()
        context = item.get("context", "")
        text = prompt_config["template"].replace(
            "{prompt}", str(item.get("prompt", ""))
        )
        text = text.replace("{context}", str(context))
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        return messages

    def _write_manifest(self, run_id: str, status: str) -> None:
        """Save the run manifest: frozen inputs, hashes, and status."""
        run = self.store.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        suite = self.store.fetchone(
            "SELECT * FROM suite_versions WHERE id = ?",
            (run["suite_version_id"],),
        )
        dataset_versions = []
        for version_id in json.loads(suite["dataset_version_ids_json"]):
            row = self.store.fetchone(
                "SELECT * FROM dataset_versions WHERE id = ?", (version_id,)
            )
            dataset_versions.append(
                {
                    "dataset_id": row["dataset_id"],
                    "version": row["version"],
                    "content_hash": row["content_hash"],
                }
            )
        rubric_versions = []
        for version_id in json.loads(suite["rubric_version_ids_json"]):
            row = self.store.fetchone(
                "SELECT * FROM rubric_versions WHERE id = ?", (version_id,)
            )
            rubric_versions.append(
                {
                    "rubric_id": row["rubric_id"],
                    "version": row["version"],
                    "content_hash": row["content_hash"],
                }
            )
        model_config = self.store.fetchone(
            "SELECT * FROM model_configs WHERE id = ?",
            (run["model_config_id"],),
        )
        manifest = {
            "run_id": run_id,
            "suite_version_id": run["suite_version_id"],
            "dataset_versions": dataset_versions,
            "rubric_versions": rubric_versions,
            "model_id": model_config["model_id"],
            "prompt_config_id": run["prompt_config_id"],
            "prompt_config_version": run["prompt_config_version"],
            "generation_settings": json.loads(run["settings_json"]),
            "budget_max_calls": run["budget_max_calls"],
            "calls_used": run["calls_used"],
            "total_items": run["total_items"],
            "completed_items": run["completed_items"],
            "status": status,
            "code_version": self.code_version,
            "created_at": run["created_at"],
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
        }
        self.store.update(
            "runs", run_id, {"manifest_json": json.dumps(manifest)}
        )

    def get_manifest(self, org_id: str, run_id: str) -> dict:
        """Return the saved manifest for a run."""
        run = self.get_run(org_id, run_id)
        if not run.get("manifest_json"):
            raise NotFound(f"Run {run_id} has no manifest yet.")
        return json.loads(run["manifest_json"])

    def list_failure_queue(self, org_id: str, run_id: str) -> list[dict]:
        """Return the failure queue entries for a run."""
        self.get_run(org_id, run_id)
        return self.store.fetchall(
            "SELECT * FROM failure_queue WHERE org_id = ? AND run_id = ?"
            " ORDER BY created_at",
            (org_id, run_id),
        )

    def list_run_items(self, org_id: str, run_id: str) -> list[dict]:
        """Return every item of a run with its scores attached."""
        self.get_run(org_id, run_id)
        items = self.store.fetchall(
            "SELECT * FROM run_items WHERE org_id = ? AND run_id = ?"
            " ORDER BY item_index",
            (org_id, run_id),
        )
        for item in items:
            item["scores"] = self.store.fetchall(
                "SELECT * FROM scores WHERE run_item_id = ? ORDER BY created_at",
                (item["id"],),
            )
        return items
