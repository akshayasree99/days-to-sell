# F3 v2 data contract

Two contracts: the **history tables** used to train (from DMS/CRM extracts)
and the **scoring request** sent every day for each unit on the lot. Both are
enforced in code (`dts/data.py`, `dts/serve/service.py`). Errors report table,
field and a count; they never echo values.

## 1. History tables (training)

| Table | Columns | Notes |
|---|---|---|
| `dealers` | `dealer_id`, `region`, `size_tier`, `aged_limit_days` | `aged_limit_days` = the dealer's wholesale policy (14–365). |
| `vehicles` | `vehicle_id`, `dealer_id`, `region`, `make`, `model`, `trim`, `segment`, `age_months`, `mileage`, `has_warranty_info`, `brightness`, `list_date` | One row per **stock unit**. Relistings within 7 days must be merged into one unit before loading. |
| `listing_events` | `vehicle_id`, `event_date`, `day_on_lot`, `event_type`, then the listing state *after* the event: `price_ask`, `photo_count`, `angle_coverage`, `photo_quality_score`, `background_clutter`, `missing_specs_count`, `spec_completeness_pct`, `has_inspection_report` | `event_type` ∈ LISTED, PRICE_CHANGE, PHOTOS_UPDATED, SPECS_UPDATED, INSPECTION_ADDED, SOLD_RETAIL, WHOLESALED. Exactly one LISTED per vehicle, at most one exit, nothing before the list date. |
| `engagement_weekly` | `vehicle_id`, `week_on_lot`, `week_end_date`, `leads` | Leads (or VDP inquiries) per completed week on the lot. |
| `market_supply` | `date`, `region`, `segment`, `market_days_supply` | An exogenous market feed (e.g. vAuto / Cox market days' supply). |

### Timing rules (leakage control)

- A change dated day *d* takes effect on day *d+1*. LISTED takes effect on the list date.
- Training at cutoff *C* uses only events dated before *C*, engagement weeks ending before *C* and supply before *C*. `tests/v2/test_v2_data_and_features.py` scrambles everything after *C* and asserts the features do not change.
- Event of interest: `SOLD_RETAIL`. `WHOLESALED` ends retail follow-up (cause-specific censoring) and counts as "no retail sale" for stall labels. A unit still on the lot at the cutoff is right-censored.
- Fair value is a vehicle-only model of list price (make, model, trim, segment, region, age, mileage), fitted before *C*. Training rows use 5-fold out-of-fold estimates.
- Dealer effect: a shrunken log ratio of the dealer's retail-sale rate to the network rate. Training rows use 5-fold out-of-fold values (leave-one-out leaks the label into GBMs). Unseen dealers get the network rate and are routed to input review.

## 2. Scoring request (`POST /v1/score`, `schema_version: "2"`)

One record per unit on the lot at `as_of`:

| Field | Type | Required | Range / note |
|---|---|---|---|
| `vehicle_id`, `dealer_id` | id string | yes | ≤ 64 printable characters, no surrounding spaces |
| `region`, `make`, `model`, `trim`, `segment` | string | yes | Unseen values → `REVIEW_INPUT` |
| `age_months`, `mileage` | number | yes | 0–600, 0–1,000,000 |
| `list_date` | date | yes | before `as_of` |
| `price_ask`, `initial_price_ask` | number | yes | 500–500,000 |
| `n_price_drops` | number | yes | 0–100 |
| `last_price_change_date` | date | no | between list date and `as_of` |
| `photo_count`, `angle_coverage`, `photo_quality_score`, `background_clutter`, `brightness` | number | yes | 0–200, 0–8, 0–1, 0–1, 0–1 |
| `missing_specs_count`, `spec_completeness_pct` | number | yes | 0–50, 0–100 |
| `has_inspection_report`, `has_warranty_info` | bool | yes | |
| `photos_reshot` | bool | no | Whether a re-shoot was already done (then RESHOOT_PHOTOS is not offered) |
| `market_days_supply` | number | yes | 1–1000 |
| `leads_last_week`, `leads_mean_to_date` | number | no | A missing value is scored, but routed to `REVIEW_INPUT` |
| `aged_limit_days` | number | no | The default comes from config |

### Response (per unit)

The response carries the following fields for each unit:

- **Risk signals:** `p_no_sale_30d`, `risk_tier`, `stall_flag`, `p_retail_before_aged_limit`, `expected_days_remaining_capped`, `median_days_remaining`, and the 80% interval `days_remaining_p10`–`p90`.
- **Context:** `share_of_comparables_already_sold`, which is v1's backward-looking "outlasted" figure, kept for context only.
- **Decision:** `decision`, `reason`, `tasks`, and the deterministic `decision_id`.
- **Per-task evidence:** applicability, the structural what-if uplift and days saved, the causal point estimate and its 90% lower bound, and `qualifies`.
- **Price information:** the price-drop effect, informational only.
- **Input checks:** `input_review_flags`.
- **Explanation:** included when `explain: true`.

The batch-level `drift` block reports PSI values and alerts.

## 3. Outcomes feed (`POST /v1/outcomes`)

`decision_id`, `vehicle_id`, `outcome` ∈ {SOLD_RETAIL, WHOLESALED}, `date`.
It drives the randomized-holdout lift report (`python -m dts.serve.monitoring`)
and calibration monitoring.
