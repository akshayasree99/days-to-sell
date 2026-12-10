# F3 v2 runbook: build, serve, monitor, retrain, roll back

## 0. Environment

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-v2.txt         # dev: serving deps + lifelines, xgboost, scikit-survival (GPL, benchmark only)
# service image only: pip install --no-deps -r deploy/requirements-serving.lock
```

Secrets (from Tekion's secret manager, never in files):

| Variable | Purpose |
|---|---|
| `DTS_BUNDLE_SIGNING_KEY` | ≥ 32 characters; signs manifests at build and verifies them at load |
| `DTS_API_KEYS` | Comma-separated, each ≥ 24 characters |
| `DTS_DATA_DIR` | Writable directory for the decision/outcome log (`dts_log.sqlite3`, SQLite WAL) |

The public `bundle.TEST_SIGNING_KEY` only signs synthetic demo bundles; the
API refuses to start with it unless `DTS_ALLOW_TEST_SIGNING_KEY=1`.

## 1. Build a bundle

```bash
python -m dts.pipeline simulate        # synthetic demo only; with real data, land the five tables in data/v2/raw
python -m dts.pipeline build           # backtest (reused only when data, config and code are unchanged), fit, gate, sign, promote
python -m dts.pipeline all             # synthetic: simulate, backtest, build, Fix validation (2 worlds), ceiling, stress worlds
```

`build` performs these steps:

1. Validates the five tables against the contract.
2. Runs, or reuses, the rolling-origin backtest.
3. Selects the model by the pre-registered rule.
4. Fits on everything before the cutoff.
5. Fits a causal effect model per task.
6. Evaluates gates:
   - **Detect gates** must all pass, or the bundle is not promoted.
   - **Effect gates** are per task. A failing task is disabled inside the bundle.
7. Writes `models/v2/bundles/<version>/{bundle.joblib, manifest.json, model_card.json}` and moves `LATEST`.

There is **no force flag**. To ship a bundle that fails a gate, change the
data or the configuration and rebuild. Each such change is reviewable in Git.

## 2. Serve

```bash
DTS_API_KEYS=... DTS_BUNDLE_SIGNING_KEY=... DTS_DATA_DIR=/var/lib/dts \
  uvicorn dts.serve.api:app --port 8080 --workers 2
# or: docker build -f deploy/Dockerfile -t dts-service . (bundles mounted read-only; DTS_WORKERS sets workers)
```

- Several workers are safe: the decision log is SQLite in WAL mode, and writes are idempotent per `decision_id`, so a retried request never doubles a row. Each worker holds the bundle in memory (about 1.6–2 GB peak while scoring 50k–100k units). Size workers to the container. The gateway provides TLS, rate limits and SSO.
- Scoring runs in a thread pool, so `/v1/health` answers while a large batch is being scored.
- Start-up fails closed in all of these cases: keys are missing or short, the test signing key is used, or the bundle signature or hash is bad.
- `/v1/score` caps a call at 50,000 records and processes them in chunks of 20,000.
- If the decision log cannot be written, the call returns 503 and releases no decisions.

### Nightly batch

```bash
python -m dts.serve.batch score --input inventory_YYYYMMDD.parquet --as-of YYYY-MM-DD --output decisions.parquet
```

Every batch row has `action_allowed = False`. The file is a proposal list.
Tasks are assigned through the dealer task queue, which records the assignee:

```bash
python -m dts.serve.batch tasks --input decisions.parquet --output tasks.jsonl   # dts-task-1, idempotent task_id
```

### Photos

```bash
# live: POST /v1/photo-audit, or put "photos": [base64, ...] in a /v1/score record
# history (same scorer as serving; manifest: vehicle_id, dealer_id, state_date, photo_path)
python -m dts.serve.batch photo-backfill --input photo_manifest.csv --output photo_fields.parquet
```

Limits: 60 photos per listing, 8 MB and 40 megapixels per photo, 50 listings
per audit call. Rejected photos reject only their own record.

## 3. Decisions and what people do with them

| Decision | Owner | Action |
|---|---|---|
| `QUEUE_FIX` | Merchandiser / BDC | Do the listed tasks, best first. Work down `priority_rank` (1 = highest expected value at this dealer). Each task carries its expected uplift and its causal lower bound. |
| `HOLDOUT_NO_ACTION` | No one | Deliberately no task (randomized ~10%). Do not override; this is how lift is measured. |
| `REVIEW_PRICE` | Used-car manager | Priced above market and no reliable non-price fix. The price-drop effect estimate is informational. |
| `REVIEW_OTHER` | Used-car manager | At risk, but no task has reliable evidence. Use the explanation. |
| `REVIEW_INPUT` | Data owner | An unseen dealer or category, missing leads, or an input outside the training range. Fix the data. |
| `MONITOR` | No one | Not at risk today; or WATCH tier with no task that clears the gates; or a qualifying task beyond the dealer's capacity (`TASK_QUALIFIES_BEYOND_DEALER_CAPACITY`, which can be pulled in if the team has time). |

## 4. Monitor

```bash
python -m dts.serve.monitoring --data-dir /var/lib/dts --today YYYY-MM-DD
```

The monitoring run produces two reports:

- **Lift:** QUEUE_FIX vs randomized HOLDOUT P(retail sale within 30 days), reported three ways:
  - plain difference with a 95% CI and the minimum detectable effect;
  - regression-adjusted (Lin 2013), using the model's own forecast as the covariate: unbiased, with somewhat lower variance;
  - an always-valid 95% confidence sequence, which can be checked every week and stopped as soon as it excludes zero without inflating false positives.

  The status is `measured` once the MDE is ≤ 5 points (about 1,500 holdout decisions) or the confidence sequence excludes zero. Pool across dealers.
- **Calibration:** among untreated units, mean predicted P(no sale in 30 days) vs observed.

Alert thresholds and responses:

| Signal | Threshold | Response |
|---|---|---|
| `drift.alerts` in score responses | PSI ≥ 0.25 on any monitored feature | Investigate. If it persists for 2 weeks, retrain. Recalibration is off in every build (`dts/pipeline.py`). Enabling it is a reviewed code change, justified *only if* the backtest's `recalibrated_calibration_mae_30d` beats raw. |
| Calibration abs error | > 0.05 for 2 consecutive weeks | Retrain |
| Lift CI entirely ≤ 0 | — | Switch `fix.gate_mode` to `causal_lcb` or disable tasks; escalate |

## 5. Console

```bash
python -m dts.serve.batch demo --as-of 2026-01-01 --explain     # or point DTS_CONSOLE_DECISIONS at a nightly batch file
streamlit run app_v2/console.py
```

The console shows:

- the action queue;
- unit detail: signals, task evidence and explanation;
- model health: gates, backtest, Fix validation, explanation accuracy and stress worlds;
- **Live scoring:** upload inventory and score it through the API. Set `DTS_CONSOLE_API_URL` and `DTS_CONSOLE_API_KEY` to enable it.

The console never loads a bundle.

## 6. Retrain and roll back

- Retrain **monthly**, and after any drift alert that persists. Run `python -m dts.pipeline build`. A new bundle is promoted only if it passes the gates.
- To roll back, write the previous version name into `models/v2/bundles/LATEST` and restart the containers. Old bundles stay signed and verifiable.

## 7. Onboarding a real dealer group (first time)

1. Map the DMS/CRM extract to the five tables. Merge relistings within 7 days.
   - If the source keeps only current listing state, archive a daily end-of-day snapshot and rebuild events with `dts.adapters.events_from_snapshots`. Daily snapshots reproduce events exactly. Weekly snapshots cost accuracy: see the `weekly_snapshots` stress world.
   - If there is no market feed, use `dts.adapters.market_supply_from_inventory` and check what it costs in the `no_market_feed` stress world before relying on it.
   - Backfill photo fields for history with `photo-backfill`, so training and serving use the same scorer.
2. Run `python -m dts.pipeline backtest` and read `models/v2/backtest.json`. The gates in `config/dts.yaml` were set on synthetic data and must be re-set with Tekion risk.
3. Replace every `assumption` value in `config/dts.yaml` with dealer numbers: task costs, value of a 30-day sale, aged limit, thresholds, and `max_queue_share_per_dealer` from the team's weekly capacity.
4. Run a 6–8 week **shadow period**: produce decisions, do not act on them, and compare forecasts with outcomes.
5. Start the supervised pilot with the holdout on.
