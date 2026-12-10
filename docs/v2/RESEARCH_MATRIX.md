# F3 v2: research matrix (open-source repos and methods)

This matrix covers every repository named in the two research briefs, plus the
ones found while building v2. For each, it records a decision and the reason
for it.

- **Adopted:** in the shipped service.
- **Implemented from paper:** the method is in v2, written here, with the paper cited.
- **Benchmarked:** run against v2; not shipped.
- **Reference:** read for design, not used.
- **Rejected:** not used, with the reason.

Licences marked *verified* were checked against the project's own pages
during this work (Dec 2026). Others are from package metadata or prior
knowledge; Tekion legal must confirm them before distribution. This is not
legal advice.

## Corrections to the research briefs

| Brief statement | Correction |
|---|---|
| "Alibi (Apache-2 style, source-available)", recommended for attribution | Alibi Explain and Alibi Detect moved to **Business Source License 1.1** on 22 Jan 2024; production use needs a paid licence (*verified*, Seldon licensing FAQ). Not used. |
| pyiqa / IQA-PyTorch recommended to replace the photo heuristic | README licence is **CC BY-NC-SA 4.0 (non-commercial)** (*verified*, GitHub/PyPI README). It cannot ship in a Tekion product. Kept as a research reference only. |
| SDV recommended for multi-table data | SDV is **BSL 1.1, free for non-commercial use** (*verified*, PyPI/README). Not used; v2 has its own event-level simulator. |
| "Stanford PluRel (Apache-2, 90★)" | Not found as described; not used. |
| "SynthCity ... actively maintained (Nov 2026)" | Date unverifiable; irrelevant because generic generators cannot plant known causal effects (see the data section). |
| "XGBoost/LightGBM AFT ... both support AFT" | XGBoost supports `survival:aft` and `survival:cox`; LightGBM has **no** survival objective. v2 uses LightGBM through the Poisson reduction instead (below). |
| "Use lifelines/scikit-survival C-index/IBS" | scikit-survival is GPL-3.0. v2 implements Uno C, IPCW Brier/IBS and D-calibration in-house and cross-checks them against scikit-survival in dev-only tests. |

## DETECT: survival modelling

| Repo / method | Licence | Decision | Why |
|---|---|---|---|
| **Piecewise-exponential reduction to Poisson + GBM**: Bender, Rügamer, Scheipl & Bischl, *A General Machine Learning Framework for Survival Analysis* (ECML-PKDD 2020); R `pammtools` | paper | **Implemented from paper** (`dts/detect/models.py`) | Lets any Poisson learner model survival with **time-varying covariates** (price drops, re-shoots), nonlinearity and interactions. v1 could not use listing changes at all. |
| **Landmarking / dynamic prediction**: van Houwelingen, *Scand. J. Stat.* 2007 | paper | **Implemented from paper** (`landmark_rows`) | Forecasting from today's age needs the hazard *under the dealer's usual future behaviour*. Without it, frozen-covariate forecasts were biased (30-day calibration error 0.092 → 0.028). |
| **Competing risks via cause-specific hazards** (Putter, Fiocco & Geskus, *Stat. Med.* 2007; the PEM reduction handles each cause as its own Poisson target) | papers | **Implemented** (`CompetingRiskLandmarkGBM`, v2.1, **shipped**) | Wholesale is a real exit that ends any chance of a retail sale. Modelling it next to the retail hazard, with the dealer's aged-unit limit as a feature, turns "P(no retail sale in 30 d)" into the quantity a dealer means. Stall-probability calibration error 0.065 → 0.042; recall at the same precision 0.22 → 0.29 (backtest mean). |
| LightGBM | MIT | **Adopted** (risk, structural, fair-value, propensity, outcome and CATE models) | Fast on CPU, handles categoricals and missing leads natively, licence-clean. |
| **LightGBM monotone constraints** (structural what-if model) | MIT | **Adopted** (v2.1) | Domain knowledge: better photos, completed specs or an inspection can never lower the sale hazard, and a higher price can never raise it. On true effects, it removed every wrong-sign what-if (1–5% before) and raised what-if/true correlation (specs 0.65 → 0.73, inspection 0.34 → 0.44). |
| Hyper-parameter search on the risk model | n/a | **Tested, not adopted** | Five settings were tested on two origins and all landed within ±0.003 C of the default. The model is at the data's ceiling, so a tuning stage would add cost without value. |
| soda-inria/hazardous (SurvivalBoost) | MIT (*verified*, docs) | Reference | Gradient-boosted competing-risks survival; same family as v2's approach. The API is marked unstable, so v2 does not depend on it. A candidate for a competing-risks (retail vs wholesale) v3. |
| lifelines (CoxPH, WeibullAFT) | MIT | **Benchmarked** (`static_cox`, `static_weibull_aft`) | Licence-clean linear challengers. Lost on the production task. |
| XGBoost `survival:aft` | Apache-2.0 | **Benchmarked** (`static_xgb_aft`) | Lost; worst calibration. |
| scikit-survival RSF | GPL-3.0-or-later | **Benchmarked only** (`static_rsf_benchmark_only`, never imported by the service) | Replicates v1. It lost to KM on the production task (C 0.48). GPL rules it out of shipping regardless. |
| sklearn PoissonRegressor | BSD-3 | **Benchmarked** (`pem_glm`) | Linear PEM with time-varying covariates. Better than every static model, worse than GBM. |
| pycox (DeepSurv, DeepHit, Cox-Time, PC-Hazard) | BSD-2 (metadata; not verified) | Reference | PC-Hazard is the neural version of v2's reduction. Deep models add PyTorch to serving for no shown gain on tabular data at this scale. |
| auton-survival (DSM, DeepCoxPH) | MIT (per brief) | Rejected | Deep models plus heavy dependencies; no evidence of gain on tabular inventory data. |
| TorchSurv | not verified | Rejected | Useful for custom deep losses; v2 has no deep model. |
| dev-survivors | not verified | Rejected | Small project; the PEM-GBM covers categorical and missing handling. |
| survival-intro (Chen) | teaching code | Reference | Background. |
| soda-inria/survival-analysis-benchmark | not verified | Reference | Its time-split protocol informed the v2 rolling-origin backtest. |

## DETECT: evaluation, calibration, uncertainty

| Repo / method | Licence | Decision | Why |
|---|---|---|---|
| Uno et al. 2011 IPCW C; Graf et al. 1999 Brier/IBS; Haider et al. 2020 D-calibration | papers | **Implemented** (`dts/detect/metrics.py`) | Licence-clean. Cross-checked against scikit-survival to 1e-6 on tie-free data. |
| SurvivalEVAL (shi-ang) | not verified | Reference | The same metric set. v2 reimplemented the metrics instead of adding a dependency. |
| CSD, Conformalized Survival Distributions (Qi, Yu & Greiner, ICML 2024; github.com/shi-ang/CSD) | repo licence not verified | **Implemented a simpler relative** (`dts/detect/calibrate.py`, IPCW isotonic) | Post-hoc, ranking-preserving recalibration. The pre-registered rule applied it only if it helped out of time; **it did not** (0.056 vs 0.033), so it ships **disabled** as a drift-response tool. |
| Conformalized survival analysis (Candès, Lei & Ren, JRSS-B 2023); DR version (arXiv 2412.09729) | papers | Reference | Lower predictive bounds need exogenous censoring. Here censoring is policy-driven (wholesale). v2 reports an 80% interval whose coverage is measured (0.80), instead of claiming a conformal guarantee. |
| MAPIE, puncc | BSD-3 / not verified | Rejected | Classification/regression conformal; not censoring-aware. |
| Two-parameter cumulative-hazard recalibration, H' = a·H^b (v2.1) | in-house | **Implemented, ships disabled** | A low-variance alternative to the isotonic map. Out of time it did not help either (0.059 vs raw 0.037), so the raw model stays. The build enables it automatically only under a pre-registered rule. |

## EXPLAIN: peers, attribution, photos

| Repo / method | Licence | Decision | Why |
|---|---|---|---|
| Gower distance (Gower 1971); `gower`, `gower_exp` | not verified | **Implemented from paper** (`dts/explain/contrast.py`) | About 15 lines; mixed categorical and numeric. Tiered peers drawn from the past only (no future peers). |
| py-statmatch, pymatchit-causal, CohortMatch, cem | not verified | Reference | Matching for causal designs; v2 needs nearest comparable sellers, not balance. |
| FAISS / HNSWlib | MIT / Apache-2.0 | Rejected for now | Exact Gower within model/segment is fast enough; revisit above about 1M candidate peers. |
| Exact group Shapley (kept from v1) | n/a | **Adopted** | Exact for 5 groups (32 coalitions); additivity error < 1e-6. A reliability label (peer agreement) was added. |
| SHAP | MIT | Reference | TreeExplainer explains one tree output, not a contrast in expected days between two cars. |
| Alibi | **BSL 1.1** | **Rejected** | Licence (see corrections). |
| idealo/imagededup | Apache-2.0 (not re-verified) | **Implemented the method** (`dhash`, `near_duplicates`) | Stock or reused photo detection with no dependency. |
| No-reference quality measures: Immerkær fast noise estimate (*CVIU* 1996), Hasler & Süsstrunk colourfulness (2003), noise-corrected Laplacian sharpness, highlight/shadow clipping | papers | **Implemented** (`quality_features`, v2.1) | Licence-clean measures. `degradation_benchmark` checks that blur, darkening, over-exposure, noise and down-scaling each lower the score monotonically (5/5). |
| Learned quality model on dealer labels (`LearnedQualityScorer`) | in-house (scikit-learn, BSD-3) | **Implemented; enabled only when labels exist** | Gradient boosting on the measures plus the heuristic score. On labelled synthetic degradations: cross-validated Spearman 0.93–0.96 vs heuristic 0.71–0.79. It is `ready` only above a threshold and above the heuristic. |
| OpenCLIP | MIT code (*verified*); weights carry their own licences | **Adapter, off by default** (`ClipViewClassifier`) | Zero-shot view labels → `angle_coverage` without hand labelling. Needs a weights-licence review and a dealer-labelled validation set. |
| pyiqa / IQA-PyTorch | **CC BY-NC-SA 4.0** | **Rejected** | Non-commercial. |
| NIMA implementations (idealo/image-quality-assessment; titu1994) | Apache-2.0 / MIT (not verified) | Reference | Candidate learned quality model, after dealer-photo labelling. |
| detect-good-car-picture; AutoInspect view classifier; CompCars | small repos / gated data | Reference | Starting points for a view classifier; the data must be rebuilt. |
| FiftyOne, CVAT | Apache-2.0 / MIT | Reference | Labelling tools for the photo validation set. |

## FIX: counterfactuals and causal evidence

| Repo / method | Licence | Decision | Why |
|---|---|---|---|
| **Target-trial emulation** (Hernán & Robins 2016) with **treatment fixed at time zero** (Hernán, Sauer, Hernández-Díaz, Platt & Shrier, *J. Clin. Epidemiol.* 2016, on immortal time) | paper | **Implemented, v2.2** (`dts/fix/effects.py`, `design="daily"`) | Daily sequential trials; treated = the task was done that day. The v2.1 design ("task within 7 days") let cars that sold before their delayed task count as untreated. In a simulated world where tasks do nothing, it reported −0.03 to −0.04; the daily design reports ≈ 0. Untreated person-days are sampled at a known rate and inverse-weighted (propensity fitted with the weights; overlap judged on the sample scale). |
| Clone–censor–weighting (Maringe et al., *Int. J. Epidemiol.* 2020) | paper | Considered | Also removes immortal time and keeps a 7-day grace period. It needs a time-varying censoring model and does not give the doubly robust per-group (GATES) bounds the gate relies on, so the daily design was preferred. |
| **Cross-fitted AIPW / DML** (Robins et al. 1994; Chernozhukov et al. 2018) | papers | **Implemented** | Doubly robust; recovered true effects (or erred on the safe side) on synthetic truth. |
| **DR-learner CATE** (Kennedy 2023) + **GATES/BLP** (Chernozhukov, Demirer, Duflo & Fernández-Val, *Econometrica* 2025) | papers | **Implemented** | Honest per-quartile effects with confidence bounds, and a heterogeneity test. |
| E-value (VanderWeele & Ding 2017); permutation placebo | papers | **Implemented** | Refutation; the placebo is a promotion gate per task. |
| **Truth-checked explanations** (exact group Shapley on the simulator's true hazard, `dts/sim/explain_truth.py`) | in-house | **Implemented, v2.2** | Measures whether the model's "why" matches the real cause: top-driver agreement and rank correlation, by reliability label. |
| EconML (`CausalForestDML`, `DRLearner`) | MIT | Reference (same estimators) | Not adopted, to keep the serving image small and auditable. A drop-in path if Tekion prefers a maintained library. |
| DoWhy | MIT | Reference | The refutation ideas (placebo, sensitivity) were adopted. |
| DiCE | MIT | Rejected | It searches feature edits on a *predictive* model, which is the v1 failure mode (the v1 replica queued nothing on realistic data). v2 recommends tasks. |
| CARLA, CEL, ElliCE | not verified | Rejected | Recourse benchmarks for classifiers; same objection as DiCE. ElliCE's multi-model validity idea is covered by the hybrid gate (model what-if **and** causal evidence). |
| CVXPY / OR-Tools / Pyomo | Apache-2.0 / Apache-2.0 / BSD | Rejected for now | With 3 tasks per car, exact enumeration is optimal. Dealer capacity is handled by ranking on expected value within each dealer (`apply_capacity`), which is optimal for a single capacity constraint with unit task slots. |
| Lin (2013) regression-adjusted experiment estimator ("CUPED") | paper | **Implemented** (`monitoring.lift_report`) | An unbiased holdout lift with lower variance, using the model's own forecast as the covariate. The gain is modest at C ≈ 0.6 (about 7% variance reduction in simulation), and it is reported as such. |
| Time-uniform confidence sequences (Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas 2023) | paper | **Implemented** (`monitoring.confidence_sequence`) | Lets managers check lift every week and stop early without inflating false positives. 99.5% coverage of the true lift in simulation. |
| Stress worlds that break the simulator's own assumptions (hidden confounding, weak effects, other baseline shape, weak lead signal, untouched seed) | in-house | **Implemented** (`dts/sim/scenarios.py`) | Guards against a method looking good only because it matches the simulator it was built on. The configuration is frozen across worlds. |

## Data

| Repo / method | Licence | Decision | Why |
|---|---|---|---|
| Event-level simulator with known causal effects and common random numbers (`dts/sim`) | in-house | **Adopted** | Generators that learn from data (SynthCity, SurvivalGAN, SurvDiff, SDV) cannot give per-car true effects, and those are what false comfort must be measured against. |
| SynthCity / SurvivalGAN | Apache-2.0 (per brief) | Rejected | See above. |
| SDV | **BSL 1.1** | Rejected | Licence, and the reason above. |
| SurvDiff; "Conditioning on time" (arXiv 2405.17333) | not verified | Reference | |
| Fumanguyen/drivetime-sedans-used-vehicle-market | not verified | Reference | Small; no listing-change history. |
| VinAudit guide on listing age vs days-on-lot vs days-to-sale | web article | **Adopted as a contract rule** | v2 requires one stock unit per vehicle (merge relistings within 7 days), a single exit, and an explicit start (list date). Enforced by `dts/data.py`. |
| Cox Automotive used days' supply 2025 (43–50 days) | web | **Used to calibrate** | The simulated retail median is 35 days with 21% wholesale exits. |

## Platform and monitoring

| Repo | Licence | Decision | Why |
|---|---|---|---|
| Starlette + uvicorn | BSD-3 | **Adopted** (same stack as F1) | Minimal; F1 precedent. Scoring runs in a thread pool, so the event loop (health checks) is never blocked. |
| SQLite in WAL mode (Python stdlib) | public domain | **Adopted** (`dts/serve/store.py`, v2.1) | Idempotent decision/outcome log that is safe across workers and processes, replacing the single-writer JSONL logs. A Postgres or event-bus sink can replace it behind the same `append`/`read` interface. |
| Evidently | Apache-2.0 | Reference | v2 computes PSI in-service; Evidently can be added for dashboards. |
| Pandera / Great Expectations | MIT / Apache-2.0 | Reference | `dts/data.py` enforces the contract without a dependency; swap in if Tekion standardizes on one. |
| MLflow, Feast, Prefect/Dagster, KServe/BentoML | Apache-2.0 | Platform-owned | Bundle and manifest map one-to-one onto an MLflow model registry entry. |
| nonconform, PyOD | not verified / BSD-2 | Rejected | The autoencoder backup (slide) is dropped (see slide changes). |
