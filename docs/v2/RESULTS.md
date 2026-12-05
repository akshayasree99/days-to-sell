# F3 v2 results (synthetic data)

All numbers come from the v2 simulator (`dts/sim`; seed 42: 17,970 vehicles
across dealers, median 35 days to retail sale, 21% wholesaled). They show the
method works and is measured honestly. **They are not real-dealer accuracy.**

Sources, all written by `python -m dts.pipeline all`:

| File | Contents |
|---|---|
| `models/v2/backtest.json` | Detect backtest, every model and origin |
| `models/v2/bundles/<LATEST>/model_card.json` | Gates, effects, selection |
| `models/v2/ceiling.json` | Best C-index any model could reach |
| `models/v2/fix_validation.json`, `fix_validation_seed11.json` | Fix decisions vs simulator truth |
| `models/v2/stress.json` | Five stress worlds |
| `models/v2/serving_benchmark.json` | Throughput and memory |

## 1. DETECT: rolling-origin backtest on the production task

At four origins (2025-05-31, 07-31, 09-30, 10-31), each model is fitted on
data visible before the origin. It then scores every car on the lot at that
origin *from its current age*, and its forecasts are compared with the next
60 days. A car that is wholesaled counts as **no retail sale**. The table
shows means across the four origins.

| Model | Uno C (τ = 60) | IBS 1–60 d | 30-d calib. error | Stall Brier | Stall-prob. calib. error | D-cal pass | 80% coverage | Precision @0.65 | Recall | Flag rate |
|---|---|---|---|---|---|---|---|---|---|---|
| **Competing-risk landmark PEM-GBM (shipped)** | **0.608** | **0.179** | 0.040 | **0.234** | **0.042** | 4/4 | 0.80 | **0.71** | **0.29** | 23% |
| Landmark PEM-GBM, wholesale censored (v2.0) | 0.609 | 0.180 | 0.035 | 0.246 | 0.065 | 4/4 | 0.80 | 0.71 | 0.22 | 17% |
| PEM-GBM, time-varying (used for what-ifs) | 0.589 | 0.190 | 0.066 | 0.249 | 0.076 | 1/4 | 0.81 | 0.65 | 0.33 | 29% |
| PEM Poisson GLM | 0.591 | 0.190 | 0.059 | 0.245 | 0.055 | 1/4 | 0.82 | 0.66 | 0.34 | 29% |
| Kaplan–Meier (no features) | 0.563 | 0.188 | 0.040 | 0.252 | 0.058 | 4/4 | 0.81 | 0.64 | 0.04 | 3% |
| Static Cox (v1 cross-check) | 0.488 | 0.231 | 0.182 | 0.303 | 0.196 | 0/4 | 0.69 | 0.54 | 0.07 | 8% |
| Static Weibull AFT | 0.485 | 0.233 | 0.181 | 0.305 | 0.197 | 0/4 | 0.69 | 0.54 | 0.07 | 7% |
| Static XGBoost AFT | 0.470 | 0.259 | 0.223 | 0.289 | 0.185 | 2/4 | 0.74 | 0.56 | 0.54 | 54% |
| Static RSF (v1 model; GPL, benchmark only) | 0.483 | 0.219 | 0.124 | 0.261 | 0.097 | 0/4 | 0.80 | 0.66 | 0.16 | 15% |

The base rate of "no retail sale in the next 30 days" among cars on the lot
is about 0.55–0.60.

What this shows:

1. **v1's approach fails the production task.** Static models fitted from the
   list date rank today's lot *worse than chance* (C < 0.5). They cannot see
   that a car that has survived 60 days is a different car from the one
   listed. Kaplan–Meier, which uses no features, beats them.
2. **Model selection followed a rule fixed before the results were seen:**
   among models with IBS within 1% of the best, take the lowest 30-day stall
   Brier score. Two models qualified. The competing-risk model won because it
   is calibrated on the decision probability itself: stall-probability error
   0.042 vs 0.065 when wholesale is treated as censoring. Its IBS is 0.95 × KM's.
3. **The ceiling** (`dts/sim/ceiling.py`): an oracle that knows the
   simulator's true hazard reaches C = **0.600** from observable data and
   **0.634** if it also knows each car's hidden buyer demand. v2's 0.608 sits
   between the two, because leads partly reveal demand. A C well above 0.63 on
   this data would indicate leakage.
4. **Recalibration did not help out of time.** Fitted on origin k−1 and
   applied to origin k, 30-day calibration error went from 0.037 raw to 0.056
   (isotonic) and 0.059 (hazard power, H′ = aH^b; won 0 of 3 origins). Both
   ship disabled; the backtest re-checks them on every build.

Latest-origin gates for the promoted bundle (all must pass to promote):

| Gate | Value | Limit | Pass |
|---|---|---|---|
| Uno C | 0.613 | ≥ 0.58 | ✓ |
| Beats KM C by | 0.046 | ≥ 0.02 | ✓ |
| IBS / KM IBS | 0.962 | ≤ 0.98 | ✓ |
| 30-d calibration error | 0.034 | ≤ 0.05 | ✓ |
| Stall-probability calibration error | 0.035 | ≤ 0.06 | ✓ |
| 80% interval coverage | 0.80 | ≥ 0.72 | ✓ |
| D-calibration p | 0.56 | > 0.05 | ✓ |

At the latest origin the stall flag (P ≥ 0.65) has precision 0.74, recall
0.35 and flag rate 28%. The threshold and the WATCH tier (P ≥ 0.50) are
business settings in `config/dts.yaml`.

## 2. FIX: causal effects against known truth

Each effect is estimated by cross-fitted AIPW over weekly target trials built
from the dealers' own action logs. Dealers in the simulator act on weak
leads, so the naive comparison is confounded.

| Task | v2 estimate (90% LCB) | True effect | Naive difference | Placebo mean (max of 10) | E-value |
|---|---|---|---|---|---|
| RESHOOT_PHOTOS | 0.088 (0.078) | 0.128 | 0.069 | 0.001 (0.014) | 1.71 |
| COMPLETE_SPECS | 0.043 (0.033) | 0.063 | 0.025 | −0.002 (0.008) | 1.38 |
| ADD_INSPECTION_REPORT | 0.057 (0.044) | 0.054 | 0.037 | 0.001 (0.015) | 1.43 |
| PRICE_DROP (info only) | 0.032 (0.025) | 0.032 | 0.003 | 0.003 (0.009) | 1.31 |

- Estimates are ΔP(retail sale within 30 days).
- Every error is on the safe side (under-estimation) or within one standard error.
- Ten permutation placebos per task all stayed within ±0.015, and every estimate lies beyond all ten.
- All three tasks pass the effect gates: placebo ≤ 0.03, overlap ≥ 0.8, ≥ 200 treated, estimate beyond every placebo.
- Per-group effects (GATES) and the best-linear-predictor test show real heterogeneity for photos and specs (z = 3.7, 3.0) but not for inspection (z = 0.7).

## 3. FIX: decision quality against an oracle, in independent worlds

At 2025-10-31, every eligible car (WATCH tier and up) and every applicable
task was scored by each policy. Each policy was then judged against the
simulator's true effect for that car, computed with common random numbers.

- **False comfort:** a queued task whose true effect is below the 0.03 bar.
- **Money-losing:** a queued task whose true value (effect × value of a sale) is below its cost.
- **Recall:** the share of truly worthwhile (unit, task) pairs that were queued.

| World | Policy | Queued | False comfort | Money-losing | Recall | Net value | Share of oracle |
|---|---|---|---|---|---|---|---|
| seed 42 (development) | **v2 hybrid (default)** | 773 | **3.0%** | 4.3% | 63% | $81.4k | **80%** |
| | Causal evidence only | 486 | 5.1% | 11.7% | 36% | $49.9k | 49% |
| | Model what-if only | 882 | 3.3% | 3.7% | 73% | $91.1k | 90% |
| | v1 replica (RSF + Cox, ≥ 5 days saved) | **0** | — | — | 0% | $0 | 0% |
| | Oracle | 1,130 | 0% | 0% | 100% | $101.6k | 100% |
| seed 11 (second world) | **v2 hybrid (default)** | 835 | **2.0%** | 8.0% | 75% | $82.6k | **88%** |
| | Causal evidence only | 746 | 8.3% | 13.0% | 59% | $63.7k | 68% |
| | Model what-if only | 841 | 2.0% | 8.2% | 75% | $82.6k | 88% |
| | v1 replica | 0 | — | — | 0% | $0 | 0% |
| seed 2027 (confirmatory, never used in development) | **v2 hybrid (default)** | 858 | **4.0%** | 3.3% | 76% | $95.6k | **91%** |
| | Causal evidence only | 770 | 13.3% | 8.7% | 58% | $68.6k | 66% |
| | Model what-if only | 860 | 4.0% | 3.4% | 76% | $95.6k | 91% |
| | v1 replica | 0 | — | — | 0% | $0 | 0% |

Notes:

- **The v1 replica queues nothing on realistic data.** Its static models predict that improving a car's listing *adds* 4–10 days on average (Cox −10.3 and −9.5 days saved, RSF −5.8 and −4.0), because the data are confounded: dealers improve the listings of cars that are already selling slowly.
- **Disclosed post-hoc choices.** The hybrid gate, the WATCH-tier eligibility and the monotone what-if model were chosen after the seed 42 and seed 11 results. Seed 2027 was then run once with the configuration frozen, and it confirms them.
- **The hybrid gate and the what-if alone are close; causal-only is not.** The causal lower bound blocks few tasks (24 to 136 per world). Its main job is a safeguard against what-ifs the data contradict. Causal evidence alone missed most worthwhile tasks and gave the most false comfort, because group-level effects are coarse.
- **The WATCH tier earns most of the value.** In seed 42, WATCH-tier cars (0.50 ≤ P < 0.65, not eligible in v2.0) produced $47.4k of the hybrid's $81.4k at 1.9% false comfort; in seed 11, $55.7k of $82.6k.
- **False comfort is concentrated in COMPLETE_SPECS (4.8–6.3%).** Its true effect sits near the 0.03 bar, but none of those tasks lost money. RESHOOT_PHOTOS false comfort is 0–0.4%.
- **ADD_INSPECTION_REPORT is rarely queued (2–11 tasks per world).** At $150 its cost equals the value of a 0.10 uplift, which its true effect of 0.05 rarely reaches. The few that were queued are often money-losing; the dollar amounts are negligible (seed 11: −$351). Recorded, not tuned.
- **Alternative ROI rules were tried on seeds 42 and 11.** The current rule (what-if value ≥ cost) gave the most net value at similar false comfort, so it is kept.

## 4. Stress worlds: where the simulator's own assumptions break

Every result above is measured against a simulator the same team wrote. Each
stress world changes one assumption v2 relies on, with **the configuration
and gates frozen** (`python -m dts.pipeline stress`; last two origins).

| World | What changes | C (KM) | Stall-prob. calib. error | Hybrid false comfort | Hybrid money-losing | Hybrid share of oracle | Causal-only share |
|---|---|---|---|---|---|---|---|
| `confirmatory_seed2027` | Unseen seed | 0.623 (0.561) | 0.025 | 4.0% | 3.3% | 91% | 66% |
| `hidden_confounding` | Dealers act on demand the data cannot see | 0.610 (0.556) | 0.029 | 7.0% | 6.8% | 94% | 59% |
| `weak_effects` | True task effects halved | 0.596 (0.545) | 0.025 | **16.6%** | **17.4%** | 55% | 0% (queues nothing) |
| `exponential_baseline` | Constant baseline hazard, longer scale | 0.584 (0.524) | 0.018 | 3.1% | 5.8% | 80% | 19% |
| `weak_lead_signal` | Leads barely track demand | 0.602 (0.562) | 0.034 | 3.5% | 4.5% | 91% | 46% |

What this shows:

- **Detect holds up.** In every world the model beats KM by 0.04–0.06 C, stays within the stall-probability calibration gate (0.018–0.034 vs ≤ 0.06), and keeps stall precision at 0.73–0.75. With weak lead signal, the margin over KM shrinks the most (0.040), as expected when the strongest feature loses information.
- **Causal evidence alone is the weakest policy in every world** (19–66% of oracle value; 8–13% false comfort). Under hidden confounding its false comfort is 13%, while the what-if keeps the hybrid at 94% of oracle value. This is why the default is not causal-only.
- **A different time-on-lot shape costs little.** With a constant baseline hazard the hybrid still captures 80% of oracle value at 3.1% false comfort.
- **Weak effects are the real limit.** When true effects sit at the cost line, a what-if cannot reliably tell a task just above its cost from one just below it. Hybrid false comfort reaches 17%, while net value stays positive ($16.5k, 55% of oracle). No gate tuned on stronger worlds would fix this without discarding most of the value there. In production, the randomized holdout's always-valid lift test is the safeguard: it shows a near-zero lift within weeks, and the runbook's response is to switch `fix.gate_mode` to `causal_lcb` (which queued nothing in this world) or disable the task.

## 5. Serving and the rest of the pipeline

| Check | Result |
|---|---|
| 100,000 units scored (risk, rules, all task evidence) | 88.6 s (≈ 1,130 units/s), peak RSS 1.6 GB, on an Apple-silicon laptop (arm64) shared with other heavy jobs. An earlier run on an idle machine reached ≈ 4,650 units/s. |
| 2,000 units with explanations | 27.3 s (626 flagged units explained) |
| Decision mix (100k synthetic units) | MONITOR 68.0% · QUEUE_FIX 17.6% · REVIEW_OTHER 5.7% · REVIEW_PRICE 3.5% · REVIEW_INPUT 3.2% · HOLDOUT 2.0%. Before the per-dealer capacity cap and the first-week leads rule: QUEUE_FIX 34% and REVIEW_INPUT 11.7%. |
| Decision log | SQLite WAL, idempotent per `decision_id`; two processes writing the same decisions keep one row each (test) |
| Monitoring estimator (5,000 simulated pilots) | Plain and regression-adjusted lift both unbiased; adjustment cuts variance about 7%; the always-valid 95% sequence covered the truth 99.5% of the time |
| Photo audit | Heuristic falls monotonically with blur, darkness, glare, noise and down-scaling (5/5); learned scorer rank agreement 0.93–0.96 vs heuristic 0.71–0.79 on labelled synthetic sets |
| Tests | 137 pass: v1's 79 unchanged and 58 v2. These cover leakage, metric cross-checks, planted effects, competing-risk coherence, monotone what-ifs, capacity, bundle tampering, the API, the multi-process store, determinism, monitoring, photos, stress-scenario isolation and the console. |

The serving-only environment (`deploy/requirements-serving.lock`, no GPL or
dev packages) loads, verifies and scores the bundle.
