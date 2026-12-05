"""Config, data contract and as-of (leakage) guarantees."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dts.config import load_config
from dts.data import ContractError, validate_tables
from dts.features import build_training, inventory_state, landmark_rows

CUT = pd.Timestamp("2025-09-01")


def test_business_values_need_an_assumption(cfg):
    bad = cfg.text.replace('assumption: "Share of fix-eligible units held out each weekly cycle to measure real lift."',
                           'assumption: ""')
    with pytest.raises(ValueError, match="assumption"):
        load_config(text=bad)


def test_holdout_share_is_bounded(cfg):
    with pytest.raises(ValueError, match="holdout_share"):
        load_config(text=cfg.text.replace("value: 0.10\n    assumption: \"Share", "value: 0.7\n    assumption: \"Share"))


def test_contract_reports_counts_not_values(world_tables):
    t = {k: v.copy() for k, v in world_tables.items()}
    t["listing_events"].loc[0, "photo_quality_score"] = 7.5
    with pytest.raises(ContractError) as e:
        validate_tables(t)
    assert "photo_quality_score" in str(e.value) and "7.5" not in str(e.value)


def test_contract_rejects_double_exit(world_tables):
    t = {k: v.copy() for k, v in world_tables.items()}
    ev = t["listing_events"]
    exit_row = ev[ev["event_type"] == "SOLD_RETAIL"].iloc[[0]]
    t["listing_events"] = pd.concat([ev, exit_row], ignore_index=True)
    with pytest.raises(ContractError, match="more than one exit"):
        validate_tables(t)


def test_contract_rejects_event_before_listing(world_tables):
    t = {k: v.copy() for k, v in world_tables.items()}
    i = t["listing_events"].index[t["listing_events"]["event_type"] == "PRICE_CHANGE"][0]
    t["listing_events"].loc[i, "event_date"] = pd.Timestamp("2000-01-01")
    with pytest.raises(ContractError, match="before the list date"):
        validate_tables(t)


def _scramble_future(tables, cut):
    """Change everything dated on/after ``cut``: features before ``cut`` must not move."""
    t = {k: v.copy() for k, v in tables.items()}
    ev = t["listing_events"]
    fut = ev["event_date"] >= cut
    ev.loc[fut, "price_ask"] = ev.loc[fut, "price_ask"] * 0.5
    ev.loc[fut & (ev["event_type"] == "SOLD_RETAIL"), "event_type"] = "WHOLESALED"
    eng = t["engagement_weekly"]
    eng.loc[eng["week_end_date"] >= cut, "leads"] = 999
    ms = t["market_supply"]
    ms.loc[ms["date"] >= cut, "market_days_supply"] = 500.0
    return t


def test_training_rows_do_not_see_the_future(world_tables):
    a, _, sa = build_training(world_tables, CUT)
    b, _, sb = build_training(_scramble_future(world_tables, CUT), CUT)
    cols = ["vehicle_id", "week_on_lot", "event", "exposure", "price_ask", "leads_last_week", "market_days_supply",
            "dealer_rate_log_ratio", "price_position"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))
    pd.testing.assert_frame_equal(sa, sb)


def test_inventory_state_does_not_see_the_future(world_tables):
    _, ctx, _ = build_training(world_tables, CUT)
    a = inventory_state(world_tables, CUT, ctx)
    b = inventory_state(_scramble_future(world_tables, CUT), CUT, ctx)
    cols = ["vehicle_id", "age_days", "price_ask", "leads_last_week", "market_days_supply", "photo_quality_score"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert (a["age_days"] >= 0).all()


def test_exposure_and_events_are_consistent(world_tables):
    pp, _, summary = build_training(world_tables, CUT)
    assert (pp["exposure"] > 0).all() and (pp["exposure"] <= 7).all()
    per = pp.groupby("vehicle_id").agg(days=("exposure", "sum"), ev=("event", "sum"))
    s = summary.set_index("vehicle_id").loc[per.index]
    assert np.allclose(per["days"], np.maximum(s["duration_days"], 0))
    assert (per["ev"] == s["retail_sold"].astype(int)).all()
    assert per["ev"].max() <= 1


def test_dealer_encoding_is_out_of_fold(world_tables):
    pp, ctx, _ = build_training(world_tables, CUT)
    # Out-of-fold values take at most five distinct values per dealer; leave-one-out would give one per car.
    assert pp.groupby("dealer_id")["dealer_rate_log_ratio"].nunique().max() <= 5


def test_landmark_rows_freeze_covariates(world_tables):
    pp, _, _ = build_training(world_tables, CUT)
    lm = landmark_rows(pp, horizon_days=28)
    assert (lm["weeks_since_landmark"] >= 0).all() and lm["weeks_since_landmark"].max() <= 4
    later = lm[lm["weeks_since_landmark"] > 0].copy()
    later["landmark_week"] = later["week_on_lot"] - later["weeks_since_landmark"]
    src = pp[["vehicle_id", "week_on_lot", "price_position", "photo_quality_score"]].rename(
        columns={"week_on_lot": "landmark_week"})
    g = later.merge(src, on=["vehicle_id", "landmark_week"], suffixes=("", "_src"))
    assert len(g) == len(later)
    assert np.allclose(g["price_position"], g["price_position_src"])
    assert np.allclose(g["photo_quality_score"], g["photo_quality_score_src"])
