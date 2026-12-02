# Slide claim audit

The statuses below are checked against the implementation and synthetic results.
They do not establish real-dealer performance or causal effects.

## Slide claims

| claim | status | evidence | note |
|---|---|---|---|
| Header: dealer-to-dealer gap 46.9 days versus price-band gap 5.5 days | Not supported by synthetic data | `src/console/network_gaps.py`; `tests/test_real_data_loader.py`; `data/console/network_gaps.json` | The generator has no dealer dimension; the current synthetic outputs are region-to-region and price-band gaps, not the slide's dealer and price-band figures. |
| Sourcing for the 46.9- and 5.5-day header figures | Not supported by synthetic data | `README.md`; `docs/PIPELINE_RUN.md` | Source of these two figures is not documented in this repo. Cite a real source or remove them; the prototype does not reproduce them. |
| DETECT uses an RSF to estimate S_hat(t given x) | Implemented | `src/detect/crossfit.py`; `src/detect/console_curves.py`; `tests/test_detect.py` | Fold-routed RSF survival curves are model estimates. |
| DETECT trains on sold and right-censored cars | Implemented | `src/common/schema.py`; `src/detect/train.py`; `tests/test_schema_and_data.py` | `sold` is the event and unsold cars are censored at observed snapshot exposure. |
| DETECT feature set includes vehicle/context and listing attributes | Implemented differently | `src/detect/features.py`; `src/common/schema.py`; `docs/DATA_CONTRACT.md` | `avg_daily_views` is excluded as a mediator, despite the slide feature list. |
| Stall rule is S_hat(age given x) < 0.25 | Implemented | `src/detect/crossfit.py`; `src/common/config.py`; `tests/test_detect.py` | S_hat(age|x) < 0.25 means the car has outlasted about 75% of comparable cars; it is applied using out-of-fold predictions. |
| Autoencoder backup ranks stalled cars | Not implemented | `docs/BACKTEST.md`; `src/pipeline.py` | The optional MLP evaluation was time-boxed and skipped; it is not in the pipeline and has no measured benefit result. |
| Metrics displayed include C-index and IBS | Implemented | `src/console/health.py`; `app/views/model_health.py`; `tests/test_console.py` | The displayed values are aggregated synthetic test metrics only. |
| EXPLAIN uses a contrastive similar on-time car | Implemented differently | `src/explain/peers.py`; `src/explain/run.py`; `tests/test_explain.py` | Up to five matched peers are selected by vehicle/context rules, with fallbacks; this is not a single guaranteed twin. |
| Delta_days decomposes into photo, listing, price, and other contributions | Implemented | `src/explain/attribution.py`; `tests/test_explain.py` | Exact four-group coalition values decompose the model contrast. |
| EXPLAIN uses the SHAP library | Implemented differently | `src/explain/attribution.py`; `docs/THIRD_PARTY.md` | Exact group/nested Shapley calculations are used; the SHAP package is not imported. |
| Photo bucket uses CNN score, angle coverage out of 8, brightness, and background clutter | Implemented differently | `src/explain/photo_score.py`; `src/common/synthetic_data.py`; `docs/DATA_CONTRACT.md` | The quality score is synthetic/PIL heuristic, not a CNN. Angle coverage is bounded to eight; brightness and clutter are synthetic. |
| Listing bucket includes photo count, missing specs, inspection/warranty, and views | Implemented differently | `src/detect/features.py`; `src/common/config.py`; `docs/DATA_CONTRACT.md` | Photo count, missing specs, inspection/warranty fields are represented; daily views are excluded from the model. |
| Price bucket uses price position against an XGBoost fair-value benchmark | Implemented | `src/common/fair_value.py`; `src/detect/crossfit.py`; `tests/test_detect.py` | Price position is `(price_ask - price_fair_hat) / price_fair_hat`; asking price remains unchanged. |
| Counterfactual search over editable non-price features only | Implemented | `src/fix/actions.py`; `src/fix/engine.py`; `tests/test_fix.py` | Exact enumeration searches editable non-price features only; asking price and price position are frozen. DiCE was considered during research, but is not on the slide and was not used. |
| FIX minimizes c(Delta) subject to T_hat <= T_normal | Implemented differently | `src/fix/engine.py`; `docs/DATA_CONTRACT.md`; `tests/test_fix.py` | The implementation uses a peer-parity target capped at 80 days, adds a safety margin, and requires RSF/Cox agreement. |
| FIX selects the cheapest non-price fix | Implemented differently | `src/fix/engine.py`; `tests/test_fix.py` | The implementation selects the cheapest plan among those meeting the target, safety-margin, RSF/Cox-agreement, savings, and effort rules. |
| At least 5 days saved at low effort queues the fix | Implemented differently | `src/fix/engine.py`; `config.yaml`; `tests/test_fix.py` | Five-day savings and low effort are necessary but not sufficient; the code also requires closure with the safety margin and RSF/Cox agreement. |
| No non-price fix closes the gap, so flag for manager review | Implemented | `src/fix/engine.py`; `src/fix/narrative.py`; `tests/test_fix.py` | When no eligible non-price closure is available, the plan goes to manager review with a reason code explaining the constraint. |
| Trust Gap photo-survey chart is shown | Not implemented | `app/views/model_health.py`; `tests/test_console.py` | No photo-survey dataset is available, so the slide chart is not recreated. |

## Project-added items and limitations (not slide claims)

| claim | status | evidence | note |
|---|---|---|---|
| **Fix recommendations are NOT shown to reduce days-to-sale. This needs an A/B test on real cars.** | Not supported by synthetic data | `src/fix/validate.py`; `docs/BACKTEST.md` | Post-hoc truth evaluation checks prediction behavior only; it does not establish an intervention effect. |
| Effort-to-dollar comparison uses $50 per effort point | Implemented differently | `config.yaml`; `src/fix/benchmark.py`; `docs/DATA_CONTRACT.md` | $50 per effort point is an assumption, not dealership cost data; the comparison is informational. |
| Console reads precomputed files and does not run live models | Implemented | `app/lib.py`; `src/console/export.py`; `tests/test_console.py` | The UI reads precomputed Parquet/JSON; model scoring and curve generation happen offline. |
| scikit-survival has a GPL-3.0-or-later licence | Implemented | `requirements.txt`; `docs/THIRD_PARTY.md` | The dependency licence is documented; get a licence review before product distribution. |
| Synthetic data has no dealer dimension | Not supported by synthetic data | `src/common/synthetic_data.py`; `src/console/network_gaps.py`; `data/console/network_gaps.json` | The current bundle reports no dealer dimension; it reports region and price-band gaps instead. |
| Price-led review path is only unit-tested because no price-led review occurred in the data | Implemented differently | `src/fix/engine.py`; `tests/test_fix.py`; `data/console/model_health.json` | The price-led branch is covered by unit tests, but this run has no price-led review case. |
| Per-car explanations are noisy; average top-bucket peer agreement is about 54% | Implemented | `src/console/health.py`; `data/console/model_health.json`; `app/views/model_health.py` | Peer agreement is an aggregate diagnostic, not a guarantee of an individual explanation's reliability. |
