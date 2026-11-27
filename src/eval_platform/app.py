"""FastAPI application for Production Eval Platform.

Authentication here is header based and demo grade: callers send
XUserId and XOrgId headers, and every route checks membership and
role in that organization. A production deployment must replace this
with real authentication; see docs/architecture.md.

Logs are structured JSON and secret values are redacted before they
reach the log. The /health endpoint reports liveness and the
/metrics endpoint returns run and provider counters.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse

from . import __version__
from . import auth, datasets
from .compare import (
    compare_runs,
    create_release_gate,
    evaluate_gate,
    list_gate_decisions,
    override_gate,
)
from .errors import EvalPlatformError, PermissionDenied
from .providers import ProviderClient, config_from_env
from .report import export_run_json, export_run_markdown, redact_text
from .review import (
    add_grader_suggestions,
    adjudicate,
    create_review_items,
    get_review_item,
    request_adjudication,
    submit_initial_judgment,
)
from .runner import Runner, RunSettings, default_client_factory
from .store import Store

METRICS: dict[str, int] = {
    "http_requests": 0,
    "runs_created": 0,
}


class _JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
        }
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging() -> None:
    """Configure JSON logging to stdout."""
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)


logger = logging.getLogger("productionevalplatform")


class Context:
    """The authenticated caller for one request.

    Membership is not enforced here: endpoints that need it call
    require_role through the service layer, and the user creation
    endpoint must also accept the first user of a fresh org, who is
    not a member yet. The role is resolved when present and left as
    None otherwise.
    """

    def __init__(self, store: Store, user_id: str, org_id: str) -> None:
        self.store = store
        self.user_id = user_id
        self.org_id = org_id
        try:
            self.role = auth.require_membership(store, user_id, org_id)
        except PermissionDenied:
            self.role = None


async def get_context(
    request: Request,
    xuserid: str | None = Header(default=None),
    xorgid: str | None = Header(default=None),
) -> Context:
    """Resolve the caller from headers and check org membership."""
    if not xuserid or not xorgid:
        raise PermissionDenied("XUserId and XOrgId headers are required.")
    return Context(request.app.state.store, xuserid, xorgid)


async def get_runner(request: Request) -> Runner:
    """Return the app runner from request state."""
    return request.app.state.runner


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start workers on startup and stop them on shutdown."""
    store: Store = app.state.store
    store.init_schema()
    runner: Runner = app.state.runner
    await runner.start_workers(1)
    yield
    await runner.stop_workers()
    store.close()


def create_app(store_path: str | None = None) -> FastAPI:
    """Build the FastAPI application."""
    setup_logging()
    path = store_path or os.environ.get(
        "EVAL_PLATFORM_DB", "productionevalplatform.db"
    )
    store = Store(path)
    runner = Runner(store, default_client_factory)
    app = FastAPI(
        title="Production Eval Platform", version=__version__, lifespan=lifespan
    )
    app.state.store = store
    app.state.runner = runner

    @app.exception_handler(EvalPlatformError)
    async def platform_error_handler(request: Request, exc: EvalPlatformError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.message, "detail": exc.detail},
        )

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        METRICS["http_requests"] += 1
        return await call_next(request)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/metrics")
    async def metrics(runner: Runner = Depends(get_runner)):
        return {**METRICS, **runner.metrics}

    @app.post("/orgs")
    async def create_org(request: Request, body: dict):
        return auth.create_org(request.app.state.store, body["name"])

    @app.post("/orgs/{org_id}/users")
    async def create_user(
        org_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        members = ctx.store.fetchone(
            "SELECT COUNT(*) AS n FROM memberships WHERE org_id = ?",
            (org_id,),
        )["n"]
        if members == 0:
            # A fresh org has no users yet, so the first user becomes
            # its administrator. After that, only an administrator
            # may add users.
            return auth.create_user(
                ctx.store,
                org_id,
                body["email"],
                body.get("display_name", ""),
                "administrator",
            )
        auth.require_role(ctx.store, ctx.user_id, org_id, "manage_users")
        return auth.create_user(
            ctx.store,
            org_id,
            body["email"],
            body.get("display_name", ""),
            body.get("role", "viewer"),
        )

    @app.get("/orgs/{org_id}/audit")
    async def audit(org_id: str, ctx: Context = Depends(get_context)):
        return auth.list_audit(ctx.store, org_id)

    @app.post("/datasets")
    async def create_dataset(body: dict, ctx: Context = Depends(get_context)):
        return datasets.create_dataset(
            ctx.store, ctx.org_id, ctx.user_id, body["name"], body["items"]
        )

    @app.put("/datasets/{dataset_id}")
    async def update_dataset(
        dataset_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return datasets.update_dataset(
            ctx.store, ctx.org_id, ctx.user_id, dataset_id, body["items"]
        )

    @app.get("/datasets/{dataset_id}")
    async def get_dataset(
        dataset_id: str,
        version: int | None = None,
        ctx: Context = Depends(get_context),
    ):
        return datasets.get_dataset_version(
            ctx.store, ctx.org_id, dataset_id, version
        )

    @app.post("/rubrics")
    async def create_rubric(body: dict, ctx: Context = Depends(get_context)):
        return datasets.create_rubric(
            ctx.store, ctx.org_id, ctx.user_id, body["name"], body["rubric"]
        )

    @app.put("/rubrics/{rubric_id}")
    async def update_rubric(
        rubric_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return datasets.update_rubric(
            ctx.store, ctx.org_id, ctx.user_id, rubric_id, body["rubric"]
        )

    @app.get("/rubrics/{rubric_id}")
    async def get_rubric(
        rubric_id: str,
        version: int | None = None,
        ctx: Context = Depends(get_context),
    ):
        return datasets.get_rubric_version(
            ctx.store, ctx.org_id, rubric_id, version
        )

    @app.post("/model-configs")
    async def create_model_config(
        body: dict, ctx: Context = Depends(get_context)
    ):
        return datasets.create_model_config(
            ctx.store,
            ctx.org_id,
            ctx.user_id,
            body["name"],
            body["provider_base_url"],
            body["model_id"],
            body["env_key_ref"],
        )

    @app.post("/prompt-configs")
    async def create_prompt_config(
        body: dict, ctx: Context = Depends(get_context)
    ):
        return datasets.create_prompt_config(
            ctx.store,
            ctx.org_id,
            ctx.user_id,
            body["name"],
            body["template"],
            body.get("system_prompt", ""),
        )

    @app.post("/suites")
    async def create_suite(body: dict, ctx: Context = Depends(get_context)):
        return datasets.create_suite(
            ctx.store,
            ctx.org_id,
            ctx.user_id,
            body["name"],
            body["dataset_version_ids"],
            body["rubric_version_ids"],
        )

    @app.get("/suites/{suite_id}")
    async def get_suite(
        suite_id: str,
        version: int | None = None,
        ctx: Context = Depends(get_context),
    ):
        return datasets.get_suite_version(
            ctx.store, ctx.org_id, suite_id, version
        )

    @app.post("/runs")
    async def create_run(
        body: dict,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        settings = RunSettings(**body.get("settings", {}))
        run = runner.create_run(
            ctx.org_id,
            ctx.user_id,
            body["suite_version_id"],
            body["model_config_id"],
            body["prompt_config_id"],
            idempotency_key=body.get("idempotency_key"),
            budget_max_calls=int(body.get("budget_max_calls", 100)),
            settings=settings,
        )
        METRICS["runs_created"] += 1
        await runner.enqueue(run["id"])
        return run

    @app.get("/runs/{run_id}")
    async def get_run(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.get_run(ctx.org_id, run_id)

    @app.get("/runs/{run_id}/progress")
    async def get_progress(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.get_progress(ctx.org_id, run_id)

    @app.get("/runs/{run_id}/manifest")
    async def get_manifest(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.get_manifest(ctx.org_id, run_id)

    @app.get("/runs/{run_id}/items")
    async def get_items(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.list_run_items(ctx.org_id, run_id)

    @app.get("/runs/{run_id}/failures")
    async def get_failures(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.list_failure_queue(ctx.org_id, run_id)

    @app.post("/runs/{run_id}/cancel")
    async def cancel_run(
        run_id: str,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        return runner.cancel_run(ctx.org_id, run_id, ctx.user_id)

    @app.post("/runs/{run_id}/resume")
    async def resume_run(
        run_id: str,
        body: dict,
        ctx: Context = Depends(get_context),
        runner: Runner = Depends(get_runner),
    ):
        auth.require_role(ctx.store, ctx.user_id, ctx.org_id, "resume_run")
        return await runner.resume_run(
            run_id, budget_max_calls=body.get("budget_max_calls")
        )

    @app.post("/runs/{run_id}/reviews")
    async def create_reviews(
        run_id: str, ctx: Context = Depends(get_context)
    ):
        return create_review_items(ctx.store, ctx.org_id, run_id, ctx.user_id)

    @app.get("/reviews/{review_id}")
    async def get_review(
        review_id: str, ctx: Context = Depends(get_context)
    ):
        return get_review_item(ctx.store, ctx.org_id, review_id, ctx.user_id)

    @app.post("/reviews/{review_id}/judgment")
    async def submit_judgment(
        review_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return submit_initial_judgment(
            ctx.store,
            ctx.org_id,
            review_id,
            ctx.user_id,
            body["dimension_scores"],
            body.get("evidence_notes", ""),
            body.get("failure_types", []),
        )

    @app.post("/reviews/{review_id}/adjudication-request")
    async def adjudication_request(
        review_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return request_adjudication(
            ctx.store, ctx.org_id, review_id, ctx.user_id, body["reason"]
        )

    @app.post("/reviews/{review_id}/adjudicate")
    async def adjudicate_review(
        review_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return adjudicate(
            ctx.store,
            ctx.org_id,
            review_id,
            ctx.user_id,
            body["final_scores"],
            body.get("notes", ""),
        )

    @app.post("/reviews/{review_id}/grader-suggestions")
    async def grader_suggestions(
        review_id: str, ctx: Context = Depends(get_context)
    ):
        config = config_from_env()
        client = ProviderClient(config)
        try:
            return await add_grader_suggestions(
                ctx.store, client, ctx.org_id, review_id
            )
        finally:
            await client.aclose()

    @app.post("/compare")
    async def compare(body: dict, ctx: Context = Depends(get_context)):
        return compare_runs(
            ctx.store, ctx.org_id, ctx.user_id, body["run_a_id"], body["run_b_id"]
        )

    @app.post("/gates")
    async def create_gate(body: dict, ctx: Context = Depends(get_context)):
        return create_release_gate(
            ctx.store,
            ctx.org_id,
            ctx.user_id,
            body["suite_version_id"],
            body["name"],
            body["rules"],
        )

    @app.post("/gates/{gate_id}/evaluate")
    async def evaluate(
        gate_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return evaluate_gate(ctx.store, ctx.org_id, gate_id, body["run_id"])

    @app.post("/gates/{gate_id}/override")
    async def override(
        gate_id: str, body: dict, ctx: Context = Depends(get_context)
    ):
        return override_gate(
            ctx.store, ctx.org_id, gate_id, body["run_id"],
            ctx.user_id, body["reason"],
        )

    @app.get("/gates/{gate_id}/decisions")
    async def gate_decisions(
        gate_id: str, ctx: Context = Depends(get_context)
    ):
        return list_gate_decisions(ctx.store, ctx.org_id, gate_id)

    @app.get("/reports/{run_id}.json")
    async def report_json(run_id: str, ctx: Context = Depends(get_context)):
        return export_run_json(ctx.store, ctx.org_id, run_id)

    @app.get("/reports/{run_id}.md")
    async def report_markdown(run_id: str, ctx: Context = Depends(get_context)):
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse(
            export_run_markdown(ctx.store, ctx.org_id, run_id),
            media_type="text/markdown",
        )

    return app
