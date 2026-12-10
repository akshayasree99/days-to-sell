# F3 v2 architecture: Days-to-Sell

## The question v2 answers

v1 asked: "Given what a car looked like when it was listed, how long until it
sells?" Its answer used a random split and static features.

The question a dealer actually asks each morning is different:

> **For each car on my lot today, at its current age, price and listing: how
> likely is it to fail to sell at retail in the next 30 days? Why, compared
> with similar cars that did sell? And which task, if any, would reliably
> change that enough to be worth its cost?**

Every component of v2 is built for that question. The components are
evaluated on that question too: a rolling-origin backtest that scores the
units on the lot at each origin date.

## Flow

```text
DMS / CRM extracts (5 tables, dts/data.py contract)
  · snapshot-only systems: dts/adapters.py rebuilds dated events from daily snapshots
  · no market feed: fallback days' supply from the group's own stock
  · raw photos: photo-backfill CLI (history) and /v1/photo-audit (live), one pinned scorer
        │
        ▼
As-of feature builder (dts/features.py) ── no information from after the cutoff
  vehicle · price vs OOF fair value · photos · specs · inspection
  · market days' supply · leads (time-varying) · OOF dealer effect
        │
        ├──► DETECT  risk model: competing-risk landmark PEM-GBM
        │            (retail hazard + wholesale hazard, LightGBM Poisson, aged-limit aware)
        │            → P(no retail sale 30 d) and P(retail before aged limit) counting a
        │              likely wholesale as "no sale", P(wholesale 30 d), expected/median
        │              days, 80% interval, stall flag (≥ 0.65), WATCH tier (≥ 0.50)
        │
        ├──► EXPLAIN Gower peers drawn from the past only (make+model+trim → make+model →
        │            make+segment → segment), for every unit someone may act on
        │            + exact 5-group Shapley on RMST(120) under the structural PEM-GBM
        │            + reliability label + photo audit (7 no-reference measures, dHash
        │              duplicates, learned scorer once dealer labels exist)
        │
        └──► FIX     tasks: RESHOOT_PHOTOS · COMPLETE_SPECS · ADD_INSPECTION_REPORT
                     (PRICE_DROP is informational only → REVIEW_PRICE)
                     eligible: WATCH tier and up (every task is evidence- and ROI-gated)
                     evidence 1: structural what-if ΔP(sale ≤ 30 d) (monotone-constrained GBM)
                     evidence 2: daily target trials (task done that day; no immortal time),
                                 weighted AIPW + DR-learner CATE → GATES lower bound
                     hybrid gate: what-if ≥ 0.03 AND value × what-if ≥ cost AND causal LCB > 0
                     per-dealer capacity: rank by expected value, cap at 20% of units
                     randomized 10% holdout (deterministic hash) for measured lift
        │
        ▼
Signed bundle (HMAC-SHA256 manifest, verified before unpickling)
  quality gates → promote → LATEST
        │
        ├──► Starlette API  /v1/score · /v1/outcomes · /v1/model-card · /v1/health
        │                   (scoring in a thread pool; SQLite WAL decision log, multi-worker)
        ├──► Batch CLI      nightly proposals (action_allowed = false); task-queue export (dts-task-1)
        ├──► Console        Streamlit (app_v2/): queue, unit detail, model health; live scoring via the API
        └──► Monitoring     PSI drift · holdout lift (plain, regression-adjusted, always-valid
                            confidence sequence) · calibration
```

## Design decisions

| Decision | Why | Alternative rejected |
|---|---|---|
| **Piecewise-exponential (PEM) reduction + LightGBM Poisson** | Supports time-varying covariates, nonlinearity, categoricals and missing leads, with an MIT licence. | v1's static RSF (GPL, no time-varying features, C 0.48 on the production task) |
| **Wholesale as a competing exit** (cause-specific hazards, aged-limit feature) | A car that will be wholesaled will not sell at retail. Treating wholesale as censoring under-states "no retail sale". The backtest selected this model under a rule fixed before its results were seen. | Wholesale-as-censoring (v2.0): stall calibration error 0.065 vs 0.042 |
| **Monotone constraints on the what-if model** | A listing fix can never be predicted to hurt. This removed wrong-sign what-ifs and reduced effect shrinkage. | Unconstrained GBM (1–5% wrong-sign what-ifs) |
| **Fix eligibility from WATCH tier; dealer capacity cap** | Tasks are gated by evidence and ROI, so a wider net finds more worthwhile tasks (net value ×3 in validation). The capacity cap keeps the list workable for a dealer. | Fix only on flagged stalls (v2.0) |
| **Daily target trials, treatment at time zero** (v2.2) | Dealers carry out tasks days after deciding; a car can sell first. "Task within 7 days" then moves early sellers into the untreated arm (immortal time). In a world where tasks do nothing, that design reported −0.03 to −0.04; the daily design reports 0.000 ± 0.01. | Weekly trials with a 7-day treatment window (v2.1); clone–censor–weighting (also valid, but loses the doubly robust per-group effects the gate uses) |
| **Explanations measured against truth** | A "why" that is not checked is a story. The simulator's true hazard gives exact true group attributions; the model's top driver matches them 0.76 of the time (HIGH label: 0.93). | Reporting explanations without an accuracy measure (v2.1) |
| **Landmark model for risk, time-varying model for what-ifs** | Forecasts must include the dealer's typical future actions. What-ifs must hold everything else fixed. Each model does one job. | One model for both: frozen covariates under-predicted sales for slow cars (calibration error 0.09) |
| **Forward-looking stall rule** P(no retail sale in 30 d) ≥ 0.65 | A probability with a decision horizon; precision is measured. | v1's S(age) < 0.25 is "already outlasted 75% of peers": backward-looking, so it flags by age alone |
| **OOF dealer encoding and fair value** | Leave-one-out encoding leaked the label into the GBM (calibration error 0.19). | Leave-one-out / in-sample encoders |
| **Exact group Shapley vs Gower peers** | Exact, additive and cheap for 5 groups. "vs peers" is what a manager understands. | SHAP TreeExplainer (wrong estimand), Alibi (BSL licence) |
| **Tasks + causal evidence, not feature edits** | Feature-edit search on a predictive model (DiCE, v1) recommends whatever the model rewards, including confounded features. | DiCE / CARLA counterfactual search |
| **Hybrid gate** | The what-if alone gave more false comfort. Causal-only missed half the real wins in one world and gave 9% false comfort in the other. Hybrid was the most stable across two worlds. | Either evidence source alone (both are available as `fix.gate_mode`) |
| **Randomized holdout** | The only unbiased measure of real lift once live. The decision ID is a deterministic hash, so the assignment can be audited. | Before/after comparisons |
| **In-house metrics** | scikit-survival is GPL. Metrics are cross-checked against it in dev-only tests. | Shipping a GPL dependency |
| **Signed bundles, no force-promote** | Tamper evidence and gate enforcement that cannot be bypassed by a flag. | Unsigned pickles |
| **Starlette + SQLite (WAL) decision log** | Same stack as F1. Idempotent writes keyed by `decision_id` are safe with several workers. Scoring runs off the event loop. | JSONL single-writer logs (v2.0); blocking scoring in the async handler |

## Module map

| Path | Role |
|---|---|
| `config/dts.yaml` | Every threshold and cost. Business values are `{value, assumption}` pairs. |
| `dts/data.py` | Contract validation and fingerprint |
| `dts/adapters.py` | Snapshots → dated events; market-supply fallback |
| `dts/features.py` | As-of features, landmark rows, future grid, encoders |
| `dts/detect/` | `models.py` (PEM-GBM, landmark, challengers), `metrics.py`, `calibrate.py`, `stall.py`, `backtest.py` |
| `dts/explain/` | `contrast.py` (peers, Shapley, narrative), `photos.py` (audit, dHash, CLIP adapter) |
| `dts/fix/` | `actions.py`, `effects.py` (trials, AIPW, CATE, GATES, placebo), `policy.py`, `validate.py` |
| `dts/serve/` | `bundle.py`, `service.py`, `api.py`, `batch.py` (score, demo, benchmark, tasks, photo-backfill), `monitoring.py`, `store.py`, `photo_intake.py` |
| `app_v2/` | Console (Streamlit); reads exported decisions and JSON model cards, and scores live through the API when configured. Never loads a bundle. |
| `dts/sim/` | Synthetic world with known effects and delayed task execution, truth oracle, `explain_truth.py` (true per-car attributions), `ceiling.py` (best achievable C), `scenarios.py` (stress worlds); test and demo only |
| `dts/pipeline.py` | simulate / backtest / build / validate-fix / ceiling / stress / all |
| `deploy/` | Dockerfile, serving requirements and full pinned lock (no GPL) |
| `tests/v2/` | Leakage, metric cross-checks, planted effects, bundle tamper, API, determinism |

## Integration with Tekion services

- **Inputs:** a nightly inventory snapshot from the DMS: one record per unit, as defined in [DATA_CONTRACT_V2.md](DATA_CONTRACT_V2.md). Leads come from the CRM. Market days' supply comes from the market data feed.
- **Outputs:**
  - Decisions go to the dealer task queue: QUEUE_FIX becomes a merchandising task, and REVIEW_* becomes a manager review.
  - Explanations go to the vehicle detail page in the console.
  - Outcomes (sold or wholesaled) are posted back through `/v1/outcomes`.
- **Platform services:**
  - The API gateway provides TLS, SSO and rate limiting.
  - The secret manager holds the signing and API keys.
  - The model registry stores the bundle and manifest.
  - The scheduler runs the nightly batch and monthly retraining.
- **Photos:** the listing service sends raw photos to `/v1/photo-audit` (or inside score records). The photo-backfill CLI computes the same fields for history.
- **Dealer task queue:** `python -m dts.serve.batch tasks` writes `dts-task-1` JSON lines (idempotent `task_id`, role, priority, evidence, explanation) for the app team's queue.
- **Shared with F1/F4:** the Starlette serving pattern, signed-bundle conventions, and the JSONL export format.
