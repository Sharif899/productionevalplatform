# Runbook

How to deploy the service, monitor it, restore data, and investigate
a failed evaluation.

## Deploy

1. Provision a host with Python 3.12.
2. Copy the project files to the host.
3. Create a virtual environment and install the package:
   `python -m venv .venv` then `.venv/bin/pip install -e .`
4. Copy `.env.example` to `.env` and set the provider values:
   `EVAL_PROVIDER_BASE_URL`, `EVAL_PROVIDER_API_KEY`,
   `EVAL_PROVIDER_MODEL`. Keep `.env` out of source control.
5. Seed the database:
   `.venv/bin/evalplatform --db productionevalplatform.db init`
6. Start the server:
   `.venv/bin/evalplatform --db productionevalplatform.db serve --host 127.0.0.1 --port 8000`
7. Put the server behind a reverse proxy with TLS for any access
   beyond the local host. The app itself does not terminate TLS.
8. Confirm `/health` returns `{"status": "ok"}`.

## Monitor

* Liveness: poll `GET /health`. A non 200 response means the process
  is down or stuck at startup.
* Counters: poll `GET /metrics`. Watch `runs_started`,
  `runs_completed`, `runs_failed`, `provider_calls`, and
  `provider_retries`. A rising `provider_retries` count points at
  provider rate limits or 5xx errors.
* Logs: the app writes one JSON object per line to stdout. Secret
  values are redacted before they reach the log. Search by `level`
  and `message`. A provider connection failure appears as a
  `ProviderError` with kind `connection`.
* Disk: the SQLite file grows with runs. Check free disk space on the
  host and keep the backup rotation below in place.

## Back up and restore data

Back up from the CLI:

```bash
evalplatform --db productionevalplatform.db backup
```

This copies the database file to a timestamped file next to it, for
example `productionevalplatform.backup.20261127T090000Z.db`. Keep at
least the last seven daily backups and copy one off the host.

Restore:

1. Stop the server.
2. Copy the chosen backup file over `productionevalplatform.db`.
3. Remove any `productionevalplatform.db-wal` and
   `productionevalplatform.db-shm` files next to it.
4. Start the server and confirm `/health` is ok.
5. Confirm a known run is visible at `/runs/{id}`.

## Investigate a failed evaluation

1. Get the run: `GET /runs/{id}`. Note the status, the error field,
   and `calls_used` against the budget.
2. Get the manifest: `GET /runs/{id}/manifest`. Confirm the suite
   version, dataset and rubric versions with hashes, model id, and
   prompt version. If the manifest is missing, the run never
   finished writing it; check the server log for the time the run
   started.
3. List the items: `GET /runs/{id}/items`. Look for items with
   status `failed` and read their error field.
4. List the failure queue: `GET /runs/{id}/failures`. Each entry
   names the item and the reason it failed after retries.
5. Check the provider side: a `429` means the endpoint rate limited
   the run; the client retries with backoff, so a failure queue full
   of rate limit errors means the configured per minute limit is too
   low for the run size. A `5xx` means the provider errored; retry
   the run later. A connection error means the provider could not be
   reached at all; check the base URL and network access.
6. Check the budget: if the run stopped with `budget_exceeded`,
   raise the budget and resume it:
   `POST /runs/{id}/resume` with `{"budget_max_calls": 200}`.
   Resume skips completed items and never duplicates results.
7. Check the review side: if a run completed but scores look wrong,
   open the review items at `GET /reviews/{id}` and read the history
   and evidence notes before changing anything.
8. If a release gate blocked the run, read the gate decision evidence
   at `GET /gates/{gate_id}/decisions`. Do not override a gate
   without a written reason; overrides are audit logged.

## Investigate a worker interruption

A run with status `interrupted` stopped on a provider connection
failure. Completed items are stored and safe.

1. Confirm the provider is reachable again from the host.
2. Resume the run: `POST /runs/{id}/resume` with an empty body.
3. Poll `/runs/{id}/progress` until the status is `completed`.
4. Confirm `completed_items` equals `total_items` and that the
   failure queue has no new entries.
5. If the same interruption repeats, check the provider status and
   the host network before resuming again.
