# Architecture

## Overview

Production Eval Platform is a small Python service: a FastAPI
application, an async runner with background workers, and a SQLite
database accessed through the standard library. The provider client
is a real OpenAI compatible chat completions client over HTTP. There
are no mock models.

A caller sends requests to the FastAPI routes, which call the domain
modules, which use the Store (SQLite). The Runner workers call the
ProviderClient, which calls the provider API.

Domain modules own one concern each:

* errors: typed errors with HTTP status codes
* store: SQLite schema and persistence helpers
* auth: organizations, users, roles, audit log
* datasets: versioned datasets, rubrics, suites, configs
* providers: OpenAI compatible client, rate limits, retries
* scorer: deterministic checks and rubric grading
* runner: async runs, resume, budgets, failure queue, manifest
* review: blind review, adjudication, append only history
* adversarial: adversarial suite definitions and guidance
* compare: run comparison and release gates
* report: Markdown and JSON export with redaction
* app: FastAPI routes, logging, health, metrics
* cli: command line: init, run, compare, review, report, serve, backup

## Data model

Every tenant owned table carries `org_id`, and every domain query
filters by it. The main tables:

* `orgs`, `users`, `memberships` (user, org, role), `audit_log`
* `datasets` and `dataset_versions` (version, content hash, items)
* `rubrics` and `rubric_versions` (dimensions, anchors, thresholds, rules)
* `model_configs` (base URL, model id, env key reference, never a secret)
* `prompt_configs` (versioned templates)
* `suites` and `suite_versions` (pinned dataset and rubric version ids)
* `runs` (status, idempotency key, budget, calls used, progress, manifest)
* `run_items` (per item status, attempts, response, usage, latency)
* `scores` (kind deterministic, grader, or human; dimension; score)
* `failure_queue` (items that failed after retries)
* `reviews` and `review_events` (append only history)
* `comparisons`, `release_gates`, `gate_decisions`

## Versioning

An edit never mutates a version in place. `update_dataset` and
`update_rubric` insert a new version row with a fresh SHA256 content
hash. Suites pin version ids, so a suite version is frozen. A run
records the suite version id and the manifest records every dataset
and rubric version with its hash, so any result can be traced back to
the exact inputs that produced it.

## Runs

`Runner.create_run` checks the idempotency key first: a repeat create
with the same key returns the existing run instead of a second run.
`execute_run` loads the frozen suite, creates one `run_items` row per
suite item (once only, by unique run and item index), then processes
pending items in order. Each item call goes through the provider
client, which applies a token bucket rate limit and a concurrency
semaphore, then retries 429 and 5xx responses with backoff. The
runner retries a failed item up to the configured maximum, then puts
it in the failure queue and moves on.

Stop conditions, checked before each item:

* Cancelled: `cancel_run` sets the run status and the worker stops.
* Budget: when calls used reaches the per run budget, the run stops
  with status `budget_exceeded` and a manifest is saved.
* Connection failure: a provider connection error stops the whole
  run with status `interrupted`. `resume_run` picks up pending items
  and skips completed ones, so recovery never duplicates results.

## Scoring

Deterministic checks run on every response and need no model call:
exact values, required fields, citation presence, refusal behavior,
forbidden content, and length limits. Rubric grading covers answers
that need judgment. A grader model may suggest scores through
`scorer.suggest_rubric_scores`, and suggestions are stored as kind
`grader`. Human judgments are stored as kind `human` and always win
when both exist. Critical failure rules in the rubric fire on low
dimension scores or failed checks, and feed the release gate.

## Review

Review items hide the model id until the reviewer submits an initial
judgment. After that the identity is shown. Judgments score each
rubric dimension, with evidence notes and failure type labels.
Adjudication needs an open adjudication request and records final
scores. Every step appends an event to `review_events`. Nothing in
the history is ever edited or deleted.

## Comparison and release gates

`compare_runs` requires both runs to share a suite version id. It
reports overall and per dimension averages, failure types, severity,
token cost, latency, and item level regressions where the candidate
scored at least one point worse than the baseline on a dimension.

A release gate holds rules: minimum overall average, minimum per
dimension scores, and a maximum count of critical failures.
`evaluate_gate` stores a blocked or passed decision with the evidence
that caused it. `override_gate` needs a reason, needs an
administrator or reviewer role, and writes an audit log entry.

## Tradeoffs

SQLite was chosen for a small, single node demonstration: zero setup,
a file that can be backed up by copying it, and transactions that
make run progress safe. It limits write concurrency, so a busy
deployment should move to PostgreSQL (see below). The in memory
async queue is simple and fits one process; a multi worker deployment
should move job state into the database or a queue service.

Header auth (`XUserId`, `XOrgId`) is demo grade. It proves the
multitenant checks work, but a production deployment must replace it
with real authentication, for example signed tokens issued by an
identity provider, and must check those tokens on every request.

Grader suggestions cost one extra provider call per item and are
optional. The run path does not call the grader, so run cost stays
predictable. Suggestions are requested from the review endpoint.

## Production path to PostgreSQL

1. Replace the SQLite store with a PostgreSQL driver and a connection
   pool. Keep the same table shapes and the same `org_id` filters.
2. Move the run queue out of memory: store queued runs in a table
   and have workers claim them with a row lock, or use a queue
   service.
3. Replace header auth with signed tokens and add per org API keys.
4. Run migrations with a migration tool and keep the versioned asset
   tables unchanged: the versioning rules do not depend on SQLite.
5. Put the provider base URL and key handling behind a secrets
   manager. Keep the rule that secrets live in the environment, never
   in the database or in code.
6. Add row level security or a database proxy as a second layer under
   the application level `org_id` filters.
7. Back up with point in time recovery and test restores regularly.
   The runbook covers the current file based backup.
