# Inventory data contract

`data/raw/inventory.parquet` is the model-visible, one-row-per-VIN inventory
snapshot. The following column names are required by
`src.common.schema.validate_inventory_df`.

| Column | Dtype | Meaning | Role |
|---|---|---|---|
| `vin_id` | string | Unique synthetic vehicle identifier | Immutable key |
| `make` | string | Vehicle manufacturer | Immutable |
| `model` | string | Vehicle model | Immutable |
| `trim` | string | Trim level | Immutable |
| `age_months` | int | Vehicle age at snapshot | Immutable |
| `mileage` | int | Odometer mileage | Immutable |
| `region` | string | Dealer market region | Immutable |
| `season` | string | Season of the inventory snapshot | Immutable context |
| `price_ask` | float | Current asking price in synthetic USD | Immutable; never editable |
| `photo_count` | int | Number of listing photos | Editable, non-price / Photo |
| `angle_coverage` | int | Number of distinct photo angles, 0–8 | Editable, non-price / Photo |
| `photo_quality_score` | float | Synthetic photo-quality score, 0–1 | Editable, non-price / Photo |
| `brightness` | float | Normalized photo brightness, 0–1 | Photo; not directly editable |
| `background_clutter` | float | Normalized background clutter, 0–1 | Photo; not directly editable |
| `missing_specs_count` | int | Number of missing listing specifications | Editable, non-price / Listing |
| `has_inspection_report` | bool | Whether an inspection report is listed | Editable, non-price / Listing |
| `has_warranty_info` | bool | Whether warranty information is listed | Listing; not directly editable |
| `spec_completeness_pct` | float | Listing specification completeness, 0–100 | Editable, non-price / Listing |
| `avg_daily_views` | float | Display-only average daily listing views | Mediator; excluded from model features and edits |
| `list_date` | datetime | Date the vehicle was listed | Immutable timestamp |
| `snapshot_date` | datetime | Inventory observation date | Immutable timestamp |
| `days_on_lot` | float | Observed time from listing to sale or snapshot | Survival duration |
| `sold` | bool | `True` if sold before snapshot; `False` if still listed | Survival event |

## Feature buckets and edits

- **Photo:** `photo_count`, `angle_coverage`, `photo_quality_score`,
  `brightness`, and `background_clutter`.
- **Listing:** `missing_specs_count`, `has_inspection_report`,
  `has_warranty_info`, and `spec_completeness_pct`.
- **Price:** `price_position = (price_ask - price_fair_hat) / price_fair_hat`.
  This is derived from the cross-fitted vehicle-only fair-value estimate and
  used by the Detect model; it is not stored in the raw parquet.
- **Immutable:** `make`, `model`, `trim`, `mileage`, `age_months`, `region`,
  `season`, and `price_ask`.
- **Editable non-price:** `photo_count`, `angle_coverage`,
  `photo_quality_score`, `missing_specs_count`, `has_inspection_report`, and
  `spec_completeness_pct`. Permitted ranges and effort cost per unit are in
  `config.yaml`; all costs are assumptions for later policy work.

`avg_daily_views` is a mediator: listing quality can affect views, and time on
lot can also affect views. It is therefore for display only, not a model feature
or an intervention.

## Right-censoring

`sold=True` is an observed sale event and `days_on_lot` is the observed time to
sale. `sold=False` means the vehicle was still on the lot at `snapshot_date`;
this is right-censored, and `days_on_lot` equals the elapsed
`snapshot_date - list_date` exposure, not an assumed sale time. Use
`src.common.schema.to_sksurv_y(df)` to convert these columns into a
scikit-survival structured target with boolean event field `sold` and floating
duration field `days_on_lot`.

The hidden fair-price values and latent sale times are written separately to
`data/raw/ground_truth.json`; neither is present in the model-visible parquet.

## Detect-phase models and outputs

- `src.common.fair_value.fit_fair_value` uses only make, model, trim,
  age_months, mileage, region, and season to estimate `price_fair_hat`.
  Training predictions are five-fold out-of-fold estimates; a separate
  full-data estimator is saved for scoring. `price_position` is
  `(price_ask - price_fair_hat) / price_fair_hat`.
- `src.detect.features.FeaturePipeline` constructs the Photo, Listing, derived
  Price, and vehicle-context features. Categorical encodings are fitted on
  training rows only. `days_on_lot`, `sold`, `avg_daily_views`, and truth fields
  are rejected if passed as model-matrix columns.
  `price_ask` remains immutable but is not itself a survival-model feature.
- `models/fair_value.joblib` stores the cross-fitted fair-value model and its
  OOF audit predictions. `models/rsf.joblib` stores the Random Survival Forest,
  training-fitted feature encoder, and the fair-value estimates used to build
  this run's features.
- `models/rsf_old.joblib` preserves the untuned Phase 2 RSF for comparison.
  `models/cox_tuned.joblib` stores the training-CV-selected CoxPH baseline.
- `models/tuning_log.json` records every sampled RSF configuration, its
  five-fold training-only IPCW C-index and IBS scores, fold-index hashes, and
  the Cox ridge-alpha scores. Model selection is complete before the fixed
  stratified test split is evaluated; the test set is not used for tuning.
- `models/test_predictions.parquet` stores held-out scores and survival
  summaries for old RSF, tuned RSF, and tuned Cox. It is an evaluation artifact,
  not training input.
- `models/stall_comparison.json` reports held-out stall precision/recall/F1 and
  average precision at the configured survival threshold; the threshold
  sensitivity table is recorded in `models/metrics.json`.
- `models/counterfactual_sanity.json` and
  `docs/figures/counterfactual_sanity.png` compare beneficial non-price edits
  on unsold held-out rows. Photo count/angle coverage and missing specs/
  completeness are coupled according to `config.yaml`; `price_ask` and
  `price_position` are held fixed. Effects are diagnostic only and never used
  for tuning or selecting the production model. `days_saved` defaults to the
  median-time estimate because its <1-day plateau share was lower than RMST's
  in this held-out diagnostic (25.4% versus 31.2%).
- The default `T_NORMAL_DAYS` is 80, the Phase 2 training-set Kaplan–Meier
  median. The synthetic DGP retains its explicit 45-day reference median so
  the base synthetic data process remains reproducible; the operational default
  is not the generator's reference intercept.
- `python -m src.detect.tune` performs the base-data tuning and held-out
  evaluation. The optional `python -m src.detect.tune --nonlinear-stress`
  command writes `data/raw/inventory_nonlinear.parquet`,
  `data/raw/ground_truth_nonlinear.json`, and
  `models/nonlinear_stress_metrics.json`. The stress test reuses the base-data
  selected hyperparameters and is a robustness check, not a headline result.
- `models/metrics.json` contains held-out RSF, CoxPH, and marginal
  Kaplan–Meier metrics, fair-value diagnostics, and the suggested training
  Kaplan–Meier median for `T_NORMAL_DAYS`. The suggestion does not overwrite
  `config.yaml`.
- `data/processed/folds.parquet` assigns every VIN to one deterministic,
  VIN-order, five-fold stratified split on `sold`. Each fold model is trained
  without its validation VINs; fair-value cross-fitting is recomputed inside
  each fold's training rows.
- `models/rsf_cv/fold_k.joblib` stores the tuned RSF, training-fitted feature
  encoder, fold-specific fair-value model, validation/train VIN audit lists,
  and the fold-matched Cox model used only as a cross-check.
- `data/processed/crossfit_features.parquet` contains each VIN's held-out fold,
  fold-only `price_fair_hat`, and derived `price_position`.
- `data/processed/stall_flags_oof.parquet` is the official console stall list:
  only currently unsold VINs, scored by the fold model that excluded that VIN.
  `data/processed/stall_flags.parquet` is retained as a **deprecated** Phase 2
  in-sample/training artifact and must not be used as the current-unit list.
- `data/processed/explanations.parquet` and
  `data/processed/explanations.json` contain one contrastive explanation per
  OOF-stalled VIN: mean group Shapley values, peer uncertainty, top bucket,
  feature drilldowns, peer metadata, and a template narrative.
- Group attribution uses all 16 coalitions for Photo, Listing, Price
  (`price_position` as stored), and Other. Within-bucket feature values use
  exact nested Shapley values across the outer group contexts, so each
  feature-drilldown sum equals its bucket attribution.
- `models/explanation_validation.json` reports aggregate RSF-vs-true and
  RSF-vs-Cox comparisons. Ground truth is used only after explanations are
  produced; the true price position is computed from the hidden true fair
  price. Bucket-mix shares use absolute attributed days so bucket proportions
  sum to one.
- `data/processed/peer_fallbacks.json` records cases where fewer than five
  exact make/model/trim peers were available and selection widened to the same
  make/model. Peer distances use scaled age and mileage; region and season are
  tie-breakers. Photo, listing, and price fields are never used for matching.
- `docs/figures/attribution_validation.png` compares per-car RSF and true
  bucket values; `docs/figures/bucket_mix.png` compares their absolute
  attribution shares.
- `src.explain.photo_score.score_photo` is a heuristic placeholder based on
  Laplacian variance, mean luminance, and edge density. It is not a CNN and
  has not been validated on real listing images; the interface can later be
  backed by a pretrained MobileNet/NIMA model.
- Run `python -m src.detect.crossfit`, then
  `python -m src.explain.run`, then `python -m src.explain.validate` to produce
  the out-of-fold stall list, explanations, validation report, and plots.
- `data/processed/stall_flags.parquet` contains the retained legacy unsold
  list, predicted survival at age, median estimate, cap flag, and fixed 0.25
  threshold. Use `stall_flags_oof.parquet` for current operational decisions.
- `docs/figures/calibration.png` compares held-out predicted survival by
  horizon/decile with within-bin Kaplan–Meier estimates.
- `docs/figures/survival_examples.png` shows six unsold example curves and
  their current ages.

## Fix phase: non-price action plans

The Fix planner uses only the official `data/processed/stall_flags_oof.parquet`
VINs. `src.fix.actions.ActionSpace` enumerates non-price candidates, preserving
each car's held-out `price_position` and immutable vehicle fields. The only
couplings are those already configured in `config.yaml`:

- Increasing `angle_coverage` raises `photo_count` to at least the new angle
  count when necessary. Both feature deltas are charged using their configured
  per-unit effort costs.
- Decreasing `missing_specs_count` raises `spec_completeness_pct` by the
  configured 8.5 percentage points per resolved missing spec, capped at 100.
  Both feature deltas are charged using their configured per-unit effort costs.

Angle coverage only increases by integer values up to the maximum observed
among sold cars. Photo quality only increases by configured increments
(`0.1`, `0.2`, `0.3` by default), capped at the sold-car 90th percentile.
Missing specifications can only be reduced, and an inspection report can only
be added. Asking price, price position, vehicle attributes, warranty
information, brightness, background clutter, and average daily views remain
unchanged. The unchanged action is always included at zero effort.

`LOW_EFFORT_MAX` is a business parameter (default 6 effort points); it is not
learned from synthetic outcomes. The default `TARGET_MODE=peer_parity` is
car-relative: the target is the mean predicted median time for that stalled
vehicle's five saved on-time peers, capped at `T_NORMAL_DAYS=80`. The earlier
global 80-day target was mismatched to the age-conditional stall rule, which
asks whether a vehicle is unusually slow given its current age. Comparing it to
one global unconditional median caused many false `NO_MODEL_GAP` results; a
peer-parity target uses the same contrast as Explain. `fixed_t_normal` remains
available for comparison.

The planner flags a vehicle for manager review when the modeled gap is at most
`GAP_TOLERANCE_DAYS=2`. A candidate only counts as a safety closure when both
cross-fitted RSF and Cox predict at most `target - SAFETY_MARGIN_DAYS` (3 days
by default). `REQUIRE_COX_AGREEMENT=true`; if RSF closes but Cox does not, the
candidate is queued only for manager review (`MODELS_DISAGREE`). A full
`QUEUE_FIX` also requires effort at or below 6 and at least 5 predicted days
saved. If only a partial affordable action qualifies, it is queued for manager
review. Price-led cases with no non-price safety closure use
`PRICE_LED_NO_NONPRICE_CLOSE`. The exact enumeration and deterministic
tie-breaks are unchanged.

Cross-fitted Cox is therefore a safety gate, not just a confidence label. If a
baseline or selected median estimate is capped, both models' candidates for
that VIN are re-scored with RMST for a consistent comparison. The defaults are
specified before looking at truth and are not changed based on post-hoc
validation.

- `data/processed/fix_plans.parquet` and
  `data/processed/fix_plans.json` contain one non-price plan per official
  OOF-stalled VIN: decision/reason, explanation top bucket, predicted before
  and after times, target, edits, effort, RSF/Cox savings, confidence, and the
  RMST-fallback indicator. The JSON additionally carries narrative and selected
  feature values for auditability.
- `models/fix_summary.json` records action-grid limits, costs, decision counts,
  runtime benchmark/projection, both-model savings, and the report-only
  sensitivity grid `TARGET_MODE x LOW_EFFORT_MAX {4,6,8} x
  GAP_TOLERANCE_DAYS {0,2,5}`.
- `models/fix_validation.json` is post-hoc synthetic-truth analysis: selected
  and all-candidate savings, oracle decisions under both target modes, default
  peer-parity decision confusion, queue false-comfort (both queue-only and
  queue-plus-review), closability recall, margin/agreement sweep, feature-bucket
  cross-tabs with small-cell flags, explain/fix consistency, and effort ratios.
  The Fix engine does not read ground truth or import the validation model.
- `models/fix_benchmark.json` reports price-only target crossings in 1%
  `price_position` steps down to the sold-car fifth percentile. It is an
  analysis-only synthetic benchmark, never a recommendation. Review-plan JSON
  records include the informational price-cut equivalent when found. Comparing
  discount dollars with effort uses `EFFORT_USD_PER_POINT=50` only as an
  **ASSUMPTION**; the dealership must supply the actual value. All benchmark
  results use synthetic data.

Run Fix planning and its post-hoc reports from the project root:

```bash
python -m src.fix.engine
python -m src.fix.benchmark
python -m src.fix.validate
```

Ground truth is used only by the explicitly post-hoc `src.fix.validate` and
`src.fix.benchmark` modules. All such results and price-cut benchmarks are
synthetic and are not evidence of real-world effect. Phase 5 has not been
started.

The evaluation in `src.detect.evaluate` consults `ground_truth.json` only after
prediction, for synthetic validation and calibration diagnostics. These
results are not evidence of real-world dealer performance.

## Reproducible pipeline and temporal validation

Run the end-to-end stages from the project root with
`python -m src.pipeline run_all --seed 42`. `--skip-tune` requires and reuses a
saved, non-smoke selection in `models/tuning_log.json`. `--fast` forces 1,500
rows and reduced tree counts for smoke checks only; it marks its tuning log and
metrics as smoke-only, and that selection cannot be used by a standard
`--skip-tune` run or the temporal backtest. The pipeline records stage timings
and output SHA-256 hashes in `docs/PIPELINE_RUN.md`.

The chronological backtest in `src.detect.backtest` sorts by `list_date`, uses
the earliest 70% as training data, and scores only later-listed vehicles.
Fair-value estimators and survival feature encoders are fit on the training
cohort only. All rows retain the common snapshot censoring rule: sold cars
have an observed sale event, and cars still listed at snapshot are
right-censored at their observed exposure. See `docs/BACKTEST.md` for the
real-dealer holdout and monitoring protocol.

`src.common.real_data_loader` reads CSV or Parquet using an explicit YAML map
from canonical schema names to source columns. Required schema validation
errors include source row indices. `dealer_id` is optional and is preserved
when mapped; when present, network gap reporting includes dealers with at least
30 records, otherwise it explicitly reports **no dealer dimension**. Example
mapping: `config/real_data_mapping.example.yml`.

For real data, photo quality and listing fields must be provided as documented
features. A production CNN may supply a calibrated `photo_quality_score` in
the existing 0–1 contract; its model/version and image coverage should be
audited separately. `avg_daily_views` remains excluded because it is a
post-listing mediator influenced by listing quality and time on lot. Do not
fit fair-value estimates, category encoders, image preprocessing, or
calibration bins using the held-out temporal cohort.

## Read-only console bundle

The console is a display-only layer over precomputed, held-out Detect scores,
Explain summaries, and Fix plans. Build its offline bundle after the upstream
artifacts are ready:

```bash
python -m src.detect.validate_oof_stalls
python -m src.console.export
streamlit run app/dashboard.py --server.headless true
```

`data/console/units.parquet` contains one row per officially OOF-flagged VIN.
It joins synthetic inventory display fields with OOF scores, explanation
summaries, and Fix plan values. It explicitly excludes all ground-truth and
truth-validation columns, including true sale times, true fair prices, and
per-unit true savings. `model_health.json` contains aggregate-only validation
metrics and input hashes. `network_gaps.json` reports Kaplan-Meier group
medians computed on the synthetic base inventory; its figures are not the
slide's figures.

`survival_curves.parquet` is scored offline by the corresponding held-out RSF
fold for each VIN, before and after the planned edit when applicable. These are
RSF model estimates, not guarantees. Streamlit reads only the precomputed
console files and calibration image; it does not load fitted model artifacts,
compute live attributions, or access ground truth. The manifest records bundle
sizes, VIN coverage, the ground-truth-column check, and survival-curve
monotonicity.

The Overview's adjustable dollars-per-effort-point control interactively
recalculates the comparison over plans that also have a price-cut benchmark.
The default $50 per point is an assumption, not a dealership cost estimate.
This fix-versus-discount comparison is informational and is not a price
recommendation.
