# Real-data adapter

The loader in `src/common/real_data_loader.py` accepts CSV and Parquet
inventories plus a YAML mapping from canonical field names to source columns.
`config/real_data_mapping.example.yml` is an identity-mapped example. The
loader prints missing source fields and reports validation/conversion failures
by input row index. It does not train a model or silently synthesize required
fields.

Required source fields map to the canonical contract in
`src/common/schema.py`:

| Canonical fields | Purpose |
|---|---|
| `vin_id`, `make`, `model`, `trim`, `age_months`, `mileage`, `region`, `season` | Vehicle identity and context |
| `price_ask`, `list_date`, `snapshot_date`, `days_on_lot`, `sold` | Price and right-censored outcome |
| `photo_count`, `angle_coverage`, `photo_quality_score`, `brightness`, `background_clutter` | Listing photo quality and coverage |
| `missing_specs_count`, `has_inspection_report`, `has_warranty_info`, `spec_completeness_pct` | Listing information |
| `avg_daily_views` | Display-only mediator; required by the current inventory contract but excluded from model features |

`dealer_id` is optional. Include it in the YAML map when present. Its
non-empty values are checked and preserved. The network-gap report uses
Kaplan-Meier medians for dealers with at least 30 records; when absent, the
report states `no dealer dimension`.

The current `photo_quality_score` must be a finite value in `[0, 1]`.
Real image pipelines may replace the synthetic placeholder with a CNN score,
but must document the model and version, training data provenance, image
coverage, calibration, missing-image handling, and score distribution. Do not
silently treat the current PIL heuristic or synthetic score as a validated
vision model.

`avg_daily_views` is excluded because listing quality and time-on-lot can both
affect views, making it a post-listing mediator and a leakage risk for a
pre-listing intervention. A real adapter should retain it for display or
separate descriptive analysis, not add it to survival features without a
separate causal and timing review.

The loader's validation is a schema gate, not a guarantee of business
semantics. Before model fitting, reconcile VIN uniqueness, timezone and
snapshot definitions, sale-event coding, currency/units, dealer identifiers,
photo-score provenance, and right-censoring rules with the data owner. Never
include ground-truth, future outcome, or post-snapshot fields in the model
input.
