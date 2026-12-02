# Chronological backtest protocol

## Synthetic implementation

Run `python -m src.detect.backtest` after the standard pipeline has produced a
non-smoke `models/tuning_log.json`, `models/metrics.json`, and
`models/test_predictions.parquet`. The backtest:

1. Sorts rows by `list_date` and VIN. The cutoff is the list date at the 70th
   percentile; rows strictly before it train the models and rows on/after it
   form the later cohort.
2. Fits the fair-value pipeline and all survival feature encoders using only
   the earlier cohort. Its within-training fair-value predictions are
   cross-fitted; later-cohort fair values are predictions from the model fit
   on training rows only.
3. Uses the selected RSF configuration and Cox alpha already recorded by
   training-only tuning. It does not tune on the later cohort.
4. Treats sold vehicles as observed events and still-unsold vehicles as
   right-censored at the shared `snapshot_date`; it never imputes a sale date
   for an unsold vehicle.
5. Reports IPCW C-index, integrated Brier score, cumulative/dynamic AUC at
   30/60/90 days, and per-horizon decile calibration (mean predicted
   survival versus Kaplan-Meier survival within each decile).
6. Scores the age-conditional stall flag on later-cohort unsold vehicles. The
   synthetic truth model is used only to define post-hoc stall-label precision
   and recall; it is not used to fit, tune, or score survival probabilities.
7. Compares temporal metrics with the standard random-split metrics and
   calibration table. The OOF stall metric is shown as a reference and is
   explicitly not described as an identical split.

Results are written to `models/temporal_backtest.json`. `models/metrics.json`
is the random-split comparison source. Results from `--fast` are not eligible
for headline reporting.

## Protocol for real dealer data

- Define a date at which all features would have been available. Train only on
  vehicles whose listing start date is earlier than the cutoff; test on the
  subsequent date window. Keep dealers and time periods represented in the
  holdout and run a second dealer-held-out assessment if dealer IDs exist.
- Freeze the cohort cutoff, target definition, feature map, model selection,
  alert threshold, and Fix safety settings before looking at holdout outcomes.
  Fit imputers, fair-value models, category encoders, image preprocessing,
  calibration mappings, and any feature selection on training rows only.
- Record each vehicle's feature-observation timestamp. Exclude data that
  arrived after the prediction timestamp, including later price edits, final
  sale outcomes, and post-listing engagement aggregates unavailable at that
  timestamp.
- At the evaluation snapshot, treat a completed sale as an event at its
  observed sale duration. Treat vehicles not sold by the snapshot as
  right-censored at elapsed exposure. Do not assign unsold vehicles a
  synthetic or assumed sale date.
- Plot predicted-versus-observed survival at 30/60/90 days, calibration
  deciles with confidence intervals, time-dependent AUC, and predicted versus
  actual time-to-sale for completed sales with censoring marks for unsold
  units. Report metrics by dealer, make/model, region, and time cohort with
  sample sizes; mark small cells as noisy.
- For Fix, first backtest plans on a later period without changing the model
  or target thresholds. Then run a randomized or carefully matched A/B test
  among eligible queued fixes, keep asking price unchanged in the non-price
  arm, log compliance and cost, and compare time-to-sale using a
  pre-registered intention-to-treat analysis. A model-predicted reduction is
  not evidence that an action caused a sale sooner.

This synthetic implementation validates the procedure's mechanics only. It
does not establish real-dealer performance or intervention effects.

The optional MLP autoencoder ranking experiment was skipped as time-boxed.
There is no measured average-precision result, and it is not wired into the
pipeline.

## Run result (seed 42, n=6,000)

The temporal cutoff was 2025-10-11: 4,198 earlier-listing training rows and
1,802 later-listing test rows. The test cohort's maximum observed follow-up
was 81 days because it shares the 2025-12-31 snapshot.

| Model | IPCW C-index | IBS | AUC@30 | AUC@60 | AUC@90 |
|---|---:|---:|---:|---:|---|
| RSF temporal | 0.696 | 0.139 | 0.725 | 0.736 | Not estimable |
| Cox temporal | 0.709 | 0.135 | 0.744 | 0.747 | Not estimable |
| RSF random split | 0.690 | 0.173 | 0.711 | 0.740 | 0.775 |
| Cox random split | 0.707 | 0.164 | 0.723 | 0.760 | 0.790 |

Temporal-minus-random changes were +0.006/+0.002 for RSF/Cox IPCW C-index,
+0.015/+0.021 at AUC@30, and -0.004/-0.013 at AUC@60. AUC@90 cannot be
compared: 90 days of outcome follow-up is unavailable in the later cohort.
The temporal IBS uses only the common 30-to-81-day supported interval; the
random-split IBS uses its wider evaluation interval, so their absolute values
are not a like-for-like degradation measure.

Across ten deciles, unweighted mean absolute predicted-versus-KM survival
difference was:

| Horizon | RSF temporal | RSF random split | Cox temporal | Cox random split |
|---|---:|---:|---:|---:|
| 30 days | 2.8% | 3.2% | 2.7% | 2.9% |
| 60 days | 3.4% | 5.6% | 3.6% | 3.1% |
| 90 days | Not estimable | 5.6% | Not estimable | 3.6% |

No observed day-90 calibration is reported because every later-cohort decile
has less than 90 days of follow-up. The detailed bin tables and estimability
flags are in `models/temporal_backtest.json`.

The age-conditional stall flag marked 11 of 1,130 later-cohort unsold vehicles;
post-hoc synthetic-label precision was 81.8% and recall 45.0%. The overall OOF
reference was 72.0% precision and 63.5% recall, but this is not an identical
cohort/split comparison. Recall is lower in the later cohort; this is a
notable limitation, not a threshold-tuning signal.
