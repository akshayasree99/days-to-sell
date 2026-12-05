# F3 v2 production readiness

## Verdict

**Ready for a shadow period and then a supervised pilot on real dealer data,
with the conditions below.**

- **Engineering is production-grade:** data contracts, signed bundles, quality gates, an API with a multi-worker-safe decision log, a nightly batch, monitoring, a read-only console, tests, and a licence-clean runtime.
- **Models are validated against known truth on synthetic data:** three independent worlds plus five stress worlds.
- **Not yet validated on real dealers.** No model can claim that before a shadow period.

## v1 → v2: what was wrong and what replaced it

| # | v1 issue | Effect | v2 fix | Evidence |
|---|---|---|---|---|
| 1 | Evaluated from the list date on a random split | Hid that the model fails on today's lot | Rolling-origin backtest that scores cars on the lot at their current age | `dts/detect/backtest.py` |
| 2 | Static RSF; no time-varying data | C 0.48 on the production task (below KM 0.56) | Competing-risk landmark PEM-GBM with price changes, re-shoots, leads and the aged limit | C 0.61 (ceiling 0.60–0.63); IBS 0.95 × KM |
| 3 | Stall rule Ŝ(age) < 0.25 was backward-looking | Flags by age; no precision | P(no retail sale in 30 d) ≥ 0.65, plus a WATCH tier ≥ 0.50 | Precision 0.71 vs base 0.55–0.60; stall-probability calibration error 0.04 |
| 4 | Wholesale counted as a sale; no dealers, leads or market supply | Optimistic and incomplete | Wholesale as a competing exit; event-level multi-dealer data | Stall calibration 0.042 vs 0.065 when wholesale is censored |
| 5 | FIX searched edits on a predictive model | Learned confounding; queued nothing on realistic data | Tasks gated by a monotone structural what-if, causal evidence and ROI; per-dealer capacity; randomized holdout | 2.0–4.0% false comfort; 80–91% of oracle value in 3 worlds |
| 6 | GPL scikit-survival at runtime | Cannot ship | MIT/BSD/Apache runtime with a pinned lock; GPL only in dev cross-checks | `deploy/requirements-serving.lock`, hygiene tests |
| 7 | Offline files only | No integration path | Signed bundle, API, batch, monitoring, console, Dockerfile | `dts/serve`, `app_v2`, `deploy/` |
| 8 | "CNN" photo score was a heuristic | Overclaimed | Noise-aware heuristic (7 measures), duplicate detection, a learned scorer that switches on only when it beats the heuristic | Degradation benchmark 5/5 |
| 9 | Leakage risks (in-sample fair value, LOO dealer encoding) | Inflated metrics | Out-of-fold encoders; as-of features; a scramble test | `test_v2_data_and_features.py` |

## Done in this repo

Data and models:

- [x] Data contract enforced in code. Errors report counts only, never values.
- [x] Leakage tests: scrambling post-cutoff data leaves features unchanged.
- [x] Metrics cross-checked against scikit-survival (dev only).
- [x] Pre-registered model selection. Backtest reuse keyed on data, config **and code** hashes.
- [x] Quality gates (including stall-probability calibration) and promotion without a force flag.
- [x] Effect gates: 10 permutation placebos per task, and the estimate must lie beyond all of them.
- [x] Discrimination ceiling computed and committed (`dts/sim/ceiling.py`).
- [x] Five stress worlds with frozen configuration (`dts/sim/scenarios.py`).

Security and determinism:

- [x] HMAC-signed bundles, verified before unpickling. Tamper and wrong-key tests.
- [x] API keys (≥ 24 characters); the test signing key is refused in serving. Start-up fails closed, and the decision log must be writable.
- [x] Deterministic decisions and holdout (hash-based). Determinism test.

Serving:

- [x] SQLite (WAL) decision and outcome log, idempotent per `decision_id`, safe with several workers.
- [x] Scoring runs off the event loop.
- [x] Input review for unseen dealers or categories, out-of-range values, and missing leads after the first week.
- [x] Per-dealer capacity: QUEUE_FIX is ranked by expected value and capped at 20% of a dealer's units.

Monitoring:

- [x] PSI drift and calibration.
- [x] Holdout lift reported three ways: plain with MDE, regression-adjusted (Lin 2013), and an always-valid confidence sequence.

Deployment and tests:

- [x] Serving benchmark at 100k units. Pinned serving lock. Non-root container with configurable workers.
- [x] Read-only Streamlit console that never loads a bundle.
- [x] Integrated into `tekion-suite` as the "Days-to-Sell v2 (production track)" page.
- [x] Test suite passes (see [RESULTS.md](RESULTS.md) §5). v1's 79 tests are unchanged.

## Conditions before acting on real cars (owned by others)

| Item | Owner |
|---|---|
| Real extracts of the 5 tables from 2–3 pilot dealers (≥ 12 months) | Data engineering / DMS |
| Replace every `assumption` in `config/dts.yaml`: task costs, value of a 30-day sale, aged-limit policy, thresholds, dealer capacity | Dealer ops / finance |
| Re-set the quality-gate limits on real backtests. The current limits were set after seeing synthetic results. | DS lead + risk |
| 6–8 week shadow period: compare forecasts with outcomes; no actions | DS + pilot dealers |
| Licence review of the runtime list ([THIRD_PARTY_V2.md](THIRD_PARTY_V2.md)) | Legal |
| Secrets in the secret manager; gateway TLS/SSO; registry entry; scheduler | Platform |
| Dealer task-queue integration (QUEUE_FIX → task with assignee, `priority_rank`) | Product / app team |
| Labelled dealer photos before enabling the learned photo scorer | DS + labelling |

## Residual risks

| Risk | Evidence | Mitigation |
|---|---|---|
| **Task effects near the cost line.** If real effects are about half the simulated ones, the what-if cannot separate worthwhile from unworthwhile tasks. | `weak_effects` world: 17% false comfort and 17% money-losing, though net value stays positive at 55% of oracle | The holdout's always-valid lift test detects a near-zero lift within weeks. Response: `fix.gate_mode: causal_lcb` (queued nothing in that world) or disable the task. Check the per-task lift in the pilot before scaling. |
| **Dealers act on information the data cannot see** | `hidden_confounding`: hybrid 7% false comfort, causal-only 13% | The structural what-if carries the decision. Placebo and E-value gates; the randomized holdout. |
| **Discrimination ceiling:** C ≈ 0.6 is modest by nature, because buyer demand is hidden | Oracle C 0.600 observable / 0.634 with demand | Decisions are probabilities with intervals, and precision is reported. Leads data quality matters most (`weak_lead_signal`: margin over KM falls to 0.04). |
| **COMPLETE_SPECS sits near the 0.03 bar** | 4.8–6.3% false comfort on that task, 0% money-losing | Monitor per-task lift. Raise its minimum uplift if lift is weak. |
| **ADD_INSPECTION_REPORT rarely qualifies,** and the few that do are often money-losing | 2–11 tasks per world; seed 11 −$351 | Negligible value at stake. Revisit the cost with dealers. |
| **Post-hoc design choices** (hybrid gate, WATCH tier, monotone what-if) | Chosen on seeds 42/11 | Confirmed once on frozen seed 2027 (91% of oracle). Re-confirm in the pilot. |
| **Recalibration is disabled** | Isotonic and hazard-power both worsened out of time | Re-checked on every build. Enable only through a reviewed change if the backtest shows a gain. |
| **Memory: about 2 GB per worker while scoring 50k units** | Serving benchmark | Size workers to the container. Use the nightly batch for full-lot scoring. |
