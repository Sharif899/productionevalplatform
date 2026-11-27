"""Command line interface for Production Eval Platform.

Commands:
  init     create the database and seed an org, users, and sample data
  run      create and execute a run for a suite version
  compare  compare two runs of the same frozen suite
  review   list pending review items for a run
  report   export a run as Markdown or JSON
  serve    start the API server
  backup   copy the database file to a timestamped backup

The CLI never holds credentials. Provider credentials come from
environment variables at run time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, auth, datasets
from .compare import compare_runs
from .report import export_run_json, export_run_markdown
from .review import create_review_items
from .runner import Runner, RunSettings, default_client_factory
from .store import Store


def _db_path(args) -> str:
    return args.db or "productionevalplatform.db"


def _load_json_file(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_init(args) -> int:
    """Create the database and seed an org with sample data."""
    store = Store(_db_path(args))
    store.init_schema()
    org = auth.create_org(store, args.org)
    admin = auth.create_user(
        store, org["id"], args.email, args.name, "administrator"
    )
    evaluator = auth.create_user(
        store, org["id"], "evaluator@example.com", "Evaluator", "evaluator"
    )
    reviewer = auth.create_user(
        store, org["id"], "reviewer@example.com", "Reviewer", "reviewer"
    )
    print(f"Organization created: {org['id']} ({org['name']})")
    print(f"Administrator: {admin['id']} ({admin['email']})")
    print(f"Evaluator: {evaluator['id']}")
    print(f"Reviewer: {reviewer['id']}")
    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    if (data_dir / "sample_dataset.jsonl").exists():
        items = [
            json.loads(line)
            for line in (data_dir / "sample_dataset.jsonl").read_text().splitlines()
            if line.strip()
        ]
        dataset = datasets.create_dataset(
            store, org["id"], admin["id"], "Sample support suite", items
        )
        rubric = json.loads((data_dir / "sample_rubric.json").read_text())
        rubric_result = datasets.create_rubric(
            store, org["id"], admin["id"], "Support answer rubric", rubric
        )
        suite = datasets.create_suite(
            store,
            org["id"],
            admin["id"],
            "Sample support suite",
            [dataset["version_id"]],
            [rubric_result["version_id"]],
        )
        print(f"Dataset version: {dataset['version_id']}")
        print(f"Rubric version: {rubric_result['version_id']}")
        print(f"Suite version: {suite['version_id']}")
        import os

        prompt_config = datasets.create_prompt_config(
            store,
            org["id"],
            admin["id"],
            "Support answer prompt",
            "Answer this question.\n\nQuestion: {prompt}\n\nContext: {context}",
            system_prompt=(
                "You are a helpful support assistant. "
                "Answer only from the supplied context."
            ),
        )
        model_config = datasets.create_model_config(
            store,
            org["id"],
            admin["id"],
            "Default model",
            os.environ.get(
                "EVAL_PROVIDER_BASE_URL", "https://api.openai.com/v1"
            ),
            os.environ.get("EVAL_PROVIDER_MODEL", "gpt-4o-mini"),
            "EVAL_PROVIDER_API_KEY",
        )
        print(f"Prompt config: {prompt_config['id']}")
        print(f"Model config: {model_config['id']}")
    store.close()
    return 0


def cmd_run(args) -> int:
    """Create and execute a run, then print the result."""
    store = Store(_db_path(args))
    store.init_schema()
    runner = Runner(store, default_client_factory)
    settings = RunSettings(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
    )
    run = runner.create_run(
        args.org,
        args.user,
        args.suite_version,
        args.model_config,
        args.prompt_config,
        idempotency_key=args.idempotency_key,
        budget_max_calls=args.budget,
        settings=settings,
    )
    print(f"Run created: {run['id']} (status {run['status']})")
    result = asyncio.run(runner.execute_run(run["id"]))
    print(f"Run finished: {result['status']}")
    print(
        f"Items: {result['completed_items']}/{result['total_items']} "
        f"completed, {result['calls_used']} calls used"
    )
    manifest = runner.get_manifest(args.org, run["id"])
    print(json.dumps(manifest, indent=2))
    store.close()
    return 0


def cmd_compare(args) -> int:
    """Compare two runs and print the comparison."""
    store = Store(_db_path(args))
    store.init_schema()
    result = compare_runs(store, args.org, args.user, args.run_a, args.run_b)
    print(json.dumps(result, indent=2))
    store.close()
    return 0


def cmd_review(args) -> int:
    """Create and list pending review items for a run."""
    store = Store(_db_path(args))
    store.init_schema()
    items = create_review_items(store, args.org, args.run, args.user)
    print(f"{len(items)} review items for run {args.run}:")
    for item in items:
        print(f"  {item['id']} status={item['status']}")
    store.close()
    return 0


def cmd_report(args) -> int:
    """Export a run as Markdown or JSON to stdout or a file."""
    store = Store(_db_path(args))
    store.init_schema()
    if args.format == "json":
        text = json.dumps(
            export_run_json(store, args.org, args.run), indent=2
        )
    else:
        text = export_run_markdown(store, args.org, args.run)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(text)
    store.close()
    return 0


def cmd_serve(args) -> int:
    """Start the API server with uvicorn."""
    import uvicorn

    from .app import create_app

    app = create_app(_db_path(args))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_backup(args) -> int:
    """Copy the database file to a timestamped backup."""
    source = Path(_db_path(args))
    if not source.exists():
        print(f"Database file not found: {source}", file=sys.stderr)
        return 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = source.with_name(f"{source.stem}.backup.{stamp}{source.suffix}")
    shutil.copy2(source, target)
    wal = source.with_suffix(source.suffix + "-wal")
    if wal.exists():
        shutil.copy2(wal, target.with_suffix(target.suffix + "-wal"))
    print(f"Backup written to {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="evalplatform",
        description="Production Eval Platform command line.",
    )
    parser.add_argument("--db", default=None, help="Database file path.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create the database and seed data.")
    init.add_argument("--org", default="Acme Evaluation")
    init.add_argument("--email", default="admin@example.com")
    init.add_argument("--name", default="Admin")
    init.set_defaults(func=cmd_init)

    run = sub.add_parser("run", help="Create and execute a run.")
    run.add_argument("--org", required=True)
    run.add_argument("--user", required=True)
    run.add_argument("--suite_version", required=True)
    run.add_argument("--model_config", required=True)
    run.add_argument("--prompt_config", required=True)
    run.add_argument("--idempotency_key", default=None)
    run.add_argument("--budget", type=int, default=100)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max_tokens", type=int, default=1024)
    run.add_argument("--max_retries", type=int, default=3)
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser("compare", help="Compare two runs.")
    compare.add_argument("--org", required=True)
    compare.add_argument("--user", required=True)
    compare.add_argument("--run_a", required=True)
    compare.add_argument("--run_b", required=True)
    compare.set_defaults(func=cmd_compare)

    review = sub.add_parser("review", help="List review items for a run.")
    review.add_argument("--org", required=True)
    review.add_argument("--user", required=True)
    review.add_argument("--run", required=True)
    review.set_defaults(func=cmd_review)

    report = sub.add_parser("report", help="Export a run report.")
    report.add_argument("--org", required=True)
    report.add_argument("--run", required=True)
    report.add_argument("--format", choices=["md", "json"], default="md")
    report.add_argument("--output", default=None)
    report.set_defaults(func=cmd_report)

    serve = sub.add_parser("serve", help="Start the API server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    backup = sub.add_parser("backup", help="Back up the database file.")
    backup.set_defaults(func=cmd_backup)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
