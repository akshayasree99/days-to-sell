# F3 slide: what to change, and why

Every change below follows from a result in [RESULTS.md](RESULTS.md) or a
licence finding in [RESEARCH_MATRIX.md](RESEARCH_MATRIX.md).

## Title / framing

| Current slide | Change to | Why |
|---|---|---|
| "Days-to-Sell" as a prediction of days | **"Days-to-Sell: risk, reason, and a fix that is proven to work"** (or keep the title and change the subtitle) | v2 answers a decision question each morning: is this car at risk, why, and which task reliably helps. |
| Header: "dealer gap 46.9 days vs price-band gap 5.5 days" | **Remove**, or replace with a cited industry figure, e.g. "Used-vehicle days' supply ran 43–50 days in 2025 (Cox Automotive)" | Neither figure has a source, and v1 could not reproduce them. |

## DETECT

| Current slide | Change to | Why |
|---|---|---|
| Random Survival Forest Ŝ(t \| x) | **Gradient-boosted survival model with time-varying listing data and wholesale as a competing exit** (piecewise-exponential LightGBM, landmark forecasting, retail + wholesale hazards) | Scored on today's lot, RSF ranked cars worse than chance (C 0.48) and lost to the no-feature baseline (KM 0.56). v2 reaches C 0.61. The best any model could reach from observable data is 0.60, and 0.63 with hidden buyer demand. RSF's library is also GPL. |
| Stall rule Ŝ(age \| x) < 0.25 | **Stall = P(no retail sale in the next 30 days) ≥ 0.65**, where a likely wholesale counts as no sale; **WATCH tier ≥ 0.50** (configurable) | The old rule means "has already outlasted 75% of similar cars". That is backward-looking and mostly flags cars by age. The new rule is a forecast: precision 0.71 (0.74 at the latest origin) against a base rate of 0.55–0.60, and recall 0.29 (0.35 latest). |
| Features: vehicle, listing, price, views | Add **leads/engagement (weekly, time-varying)**, **market days' supply** and **dealer effect**. Mark **wholesale as a competing exit**. | Leads are the strongest early signal. Wholesale is not a sale, and treating it as one inflates accuracy. |
| Price vs XGBoost fair value | **Price vs fair value (LightGBM, vehicle-only, out-of-fold)** | Out-of-fold estimation prevents the label leaking into the price feature. |
| Metrics: C-index, IBS | **C-index 0.61 (ceiling 0.60–0.63) · IBS 0.95 × baseline · stall-probability calibration error 0.04 · 80% interval coverage 0.80 · stall precision 0.71** (synthetic, rolling-origin backtest) | These are measured on the production task, with the ceiling stated. |
| Autoencoder backup | **Remove** | It was never built, and nothing shows it would add value. |
| (new) Outputs per car | **P(no retail sale in 30 d), P(retail sale before the aged limit), P(wholesale in 30 d), expected days and 80% range** | Gives a manager a probability and a range, not a single day count. |

## EXPLAIN

| Current slide | Change to | Why |
|---|---|---|
| "SHAP" attribution | **Exact group Shapley vs similar cars that sold** (5 groups: photos, listing, price, market, vehicle) **with a reliability label** | SHAP explains one model output, not "why this car vs its peers". The group method is exact and additive. Explanations of single cars are noisy, so each now shows how much its peers agree. |
| Contrastive "similar on-time car" | **Up to 5 comparable cars that already sold** (same model/trim → model → segment), drawn from the past only | Avoids peers that only sold in the future, which would leak information. |
| Photo: CNN quality score | **Photo audit: 7 no-reference quality measures + duplicate/stock-photo detection + angle coverage; a learned scorer trained on dealer-labelled photos switches on once it beats the heuristic** | No licence-clean, dealer-validated CNN exists, and pyiqa is non-commercial (CC BY-NC-SA). The heuristic falls monotonically under blur, darkness, glare, noise and low resolution. The learned scorer reached rank agreement 0.93–0.96 on labelled test sets (heuristic 0.71–0.79). |
| Trust Gap photo-survey chart | **Remove** (or cite its source) | No dataset. |

## FIX (the biggest change)

| Current slide | Change to | Why |
|---|---|---|
| Counterfactual search: min c(Δ) s.t. T̂ ≤ T_normal | **Recommend tasks with causal evidence**: re-shoot photos, complete specs, add inspection report | Searching edits on a predictive model learns confounding: dealers improve the listings of slow cars. On realistic data the v1 approach predicted that fixes *add* 8–10 days and queued nothing. |
| "≥ 5 days saved at low effort → queue" | **Queue a task only when all three hold:** (1) the model predicts ≥ +3 points P(sale in 30 d); (2) value × uplift ≥ task cost; (3) the causal lower bound for this car's group is > 0. **Then rank tasks by expected value per dealer, within capacity** | Two independent kinds of evidence plus ROI. Against known truth in three independent worlds, 2–4% of queued tasks had a true effect below the bar, and the policy captured 80–91% of the best possible value. Causal evidence alone gave up to 13% false comfort. |
| (new) Causal evidence | **Effects estimated from the dealer's own history** (target-trial emulation, doubly robust AIPW, per-group effects with confidence bounds, placebo test) | Recovered the true effects on synthetic data (e.g. inspection 0.057 vs 0.054 true), and erred on the safe side when wrong. |
| (new) Measurement | **10% randomized holdout → lift report with always-valid confidence intervals** (can be checked weekly) | The only honest proof of lift once live. |
| Price is frozen | Keep it frozen, and add **REVIEW_PRICE**: an estimated price-drop effect shown to the manager, never auto-queued | Price decisions stay with the manager. |
| "No fix closes the gap → manager review" | **REVIEW_PRICE / REVIEW_OTHER / REVIEW_INPUT** with reason codes | REVIEW_INPUT catches bad or unseen data instead of scoring it silently. |

## Architecture / readiness (add one line or a small box)

**Signed model bundle → quality gates → API + nightly batch → console → drift and lift
monitoring.** Stress-tested in five worlds that break the simulator's own
assumptions: detection beat the baseline in all five, and task selection kept
80–94% of the best possible value in four. The known limit is when task effects
are only half as large: false comfort rose to 17%, which the randomized holdout
is designed to catch. Licence-clean runtime (no GPL).

## Claims to avoid

- Any real-dealer accuracy or dollar figure. Everything is synthetic until the shadow period.
- "Causal guarantee". Say "causal evidence from the dealer's own history, verified by a randomized holdout".
