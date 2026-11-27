# Production Eval Platform

A multitenant AI evaluation platform in Python. Teams create versioned
evaluation suites, run them against approved model endpoints, review
failures with model identity hidden, compare versions, and decide
whether a model or prompt change is safe to release.

## Honest framing

This is a demonstration build of the Crestline AI Systems
specification for turning the Northstar evaluation prototype into a
secure, reliable platform. It is based on the Northstar prototype
design: Python 3.12, FastAPI, SQLite, a CLI, a five metric
deterministic scorer, comparison, an append only human review queue,
and Markdown and JSON reports.

This is not client work. No Crestline credentials were used, no real
model was evaluated, and no Northstar code was copied. The provider
client is a real OpenAI compatible chat completions client. There are
no mock models in this codebase. A live run needs a real API key and
base URL supplied through environment variables. Tests use recorded
OpenAI shaped responses served by a local stub server, so the suite
runs fully offline.

## Features

Multitenant workspaces with organizations, users, projects, and four
roles: administrator, evaluator, reviewer, and read only viewer.
Every row carries an organization id and every query filters by it,
so one organization can never see another organization data. Sensitive
admin actions are written to an audit log.

Versioned evaluation assets. Datasets, rubrics, prompt configs, and
suites are versioned, and every version carries a SHA256 content hash.
Editing an asset creates a new version. A run pins the exact versions
it started with, so an edit can never silently change a completed or
running evaluation.

Reliable async runs. Runs execute in background workers and never
block the web request. A run supports queueing, progress updates,
cancellation, per item timeouts, retries with backoff, resumable
execution, idempotency keys, per endpoint rate limits and concurrency
controls, per run budget caps, and a failure queue. Every run saves a
manifest with dataset and rubric versions, content hashes, model id,
prompt version, generation settings, timestamps, code version, and
run status.

Scoring and human review. Deterministic checks cover exact values,
required fields, citation presence, refusal behavior, and forbidden
content. Rubric grading covers answers that need judgment, with score
anchors from 1 to 5, pass thresholds, and critical failure rules. An
LLM grader may suggest scores, but suggestions are stored separately
and never override a human judgment. Review is blind: model identity
is hidden until the reviewer submits an initial judgment. Reviewers
score each rubric dimension, add evidence notes, label failure types,
and request adjudication. The full review history is append only.

Adversarial evaluation. The sample suite includes challenge cases for
conflicting instructions, unsupported claims, prompt injection inside
supplied documents, correct refusals, unsafe compliance, over refusal
of safe requests, and tool use boundaries in a sandbox with synthetic
data. Every case states the intended behavior and explains how the
grader tells a real model failure apart from an ambiguous test item.

Comparisons and release decisions. Compare two runs of the same frozen
suite: overall and per dimension scores, failure types, severity,
cost, latency, and item level regressions. A configurable release gate
blocks a candidate for critical failures even when its average score
is high. The evidence behind a blocked gate is stored with the
decision, and an authorized reviewer can record an override with a
reason. Overrides are audit logged.

Operations and security. Structured JSON logs, a metrics endpoint, a
health endpoint, database backup from the CLI, and a runbook. API
credentials come from environment variables only and are never stored
in the database, in source control, in stored prompts, in reports, or
in logs. Report export redacts secret values and bearer tokens.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e .[dev]
cp .env.example .env
```

Edit `.env` and set `EVAL_PROVIDER_API_KEY` plus the base URL and
model id for your provider. Then seed the database:

```bash
.venv/bin/evalplatform --db productionevalplatform.db init
```

Start the API server:

```bash
.venv/bin/evalplatform --db productionevalplatform.db serve
```

The API listens on http://127.0.0.1:8000. Check health at
`/health` and counters at `/metrics`.

## Pointing at the Crestline sandbox API

Set these three values in `.env` once Crestline provides them:

```bash
EVAL_PROVIDER_BASE_URL=https://sandbox.example.com/v1
EVAL_PROVIDER_API_KEY=<key from Crestline secure access process>
EVAL_PROVIDER_MODEL=<approved model id>
```

The provider client sends OpenAI compatible chat completion requests
to `{base URL}/chat/completions` with the model id from the model
config and the key from the environment variable named by that
config. No other credential handling is needed, and the key never
reaches the database or a log.

## Using the API

Requests carry two headers, `XUserId` and `XOrgId`. The user id and
organization id come from the `init` seed output or from your own
user records.

Typical flow:

1. Create a dataset, a rubric, a model config, and a prompt config.
2. Create a suite pinning one dataset version and one rubric version.
3. Create a run for the suite version with an idempotency key and a
   budget. The run executes in a background worker.
4. Poll `/runs/{id}/progress` until the run completes.
5. Create review items for the run, submit judgments, and adjudicate
   where needed.
6. Compare two runs, evaluate a release gate, and export a report.

See `docs/architecture.md` for the data model and the full route
list, and `docs/runbook.md` for deployment and operations.

## Using the CLI

```bash
evalplatform --db productionevalplatform.db init
evalplatform --db productionevalplatform.db run --org <org> --user <user> \
  --suite_version <id> --model_config <id> --prompt_config <id> --budget 100
evalplatform --db productionevalplatform.db compare --org <org> --user <user> \
  --run_a <id> --run_b <id>
evalplatform --db productionevalplatform.db review --org <org> --user <user> --run <id>
evalplatform --db productionevalplatform.db report --org <org> --run <id> --format md
evalplatform --db productionevalplatform.db backup
```

## Tests

```bash
.venv/bin/python -m pytest
```

The suite covers tenant isolation, versioning, blinding, retries,
cancellation, budget limits, release gates, recovery after a worker
interruption, idempotency, the audit log, and the provider client.
Provider tests use recorded OpenAI shaped responses served by a local
stub server in the test files. No test calls a real provider.

## Sample data

`data/sample_dataset.jsonl` holds a fictional Harborlight Mail
support assistant dataset: six normal items and seven adversarial
items, one for each adversarial category. `data/sample_rubric.json`
holds the five dimension support answer rubric. `data/knowledge_base.json`
holds the small fictional documents the items cite. All names,
companies, and documents are invented for this demonstration.

## License

MIT. See `LICENSE`.
