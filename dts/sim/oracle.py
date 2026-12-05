"""Ground-truth oracle for post-hoc validation only.

Given vehicles on the lot at a date (their observed listing state), the oracle
returns the *true* probability of a retail sale within ``days`` days, with or
without a dealer task applied today, holding every other dealer action fixed.
It uses the world's true hazard, including the dealer and vehicle frailties
no model can see. Product code must never import this module (enforced by
``tests/v2/test_v2_hygiene_and_photos.py``).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dts.config import load_config
from dts.sim import world as W
from dts.sim.simulator import TRUTH_DIR, apply_action, build_world


class Oracle:
    def __init__(self, cfg=None, truth_dir=TRUTH_DIR):
        cfg = cfg or load_config()
        meta = json.loads((truth_dir / "truth.json").read_text())
        self.world = build_world(cfg, seed=meta["seed"], arrivals_scale=meta.get("arrivals_scale", 1.0))
        v = self.world.vehicles
        self.pos = pd.Series(np.arange(len(v)), index=v["vehicle_id"])
        self.dl = self.world.dealers.set_index("dealer_id")
        self.snapshot_idx = (self.world.snapshot - self.world.start).days

    def _rows(self, state: pd.DataFrame) -> np.ndarray:
        idx = self.pos.reindex(state["vehicle_id"].astype(str)).to_numpy()
        if np.isnan(idx.astype(float)).any():
            raise KeyError("oracle: unknown vehicle_id")
        return idx.astype(int)

    def p_sale_within(self, state: pd.DataFrame, as_of, *, days: int = 30,
                      action: str | None = None, mask: np.ndarray | None = None,
                      price_cut_pct: float | None = None, vehicle_frailty: bool = True) -> np.ndarray:
        """True P(retail sale within ``days`` | on the lot at ``as_of``), other dealer actions frozen."""
        idx = self._rows(state)
        v = self.world.vehicles.iloc[idx].reset_index(drop=True)
        d = self.dl.loc[v["dealer_id"]].reset_index(drop=True)
        s = {c: state[c].to_numpy().copy() for c in ("price_ask", "photo_count", "angle_coverage",
                                                       "photo_quality_score", "background_clutter",
                                                       "missing_specs_count", "spec_completeness_pct")}
        s["has_inspection_report"] = state["has_inspection_report"].to_numpy().astype(bool)
        m = np.ones(len(state), bool) if mask is None else np.asarray(mask, bool)
        if action is not None:
            apply_action(s, action, m, skill=d["merch_skill"].to_numpy(),
                         noise=self.world.draws["reshoot_quality_noise"][idx])
        if price_cut_pct is not None:
            s["price_ask"] = np.where(m, s["price_ask"] * (1 - price_cut_pct), s["price_ask"])
        age = state["age_days"].to_numpy(int)
        c0 = ((pd.to_datetime(pd.Series(as_of if np.ndim(as_of) else [as_of] * len(state)))
               - self.world.start).dt.days.to_numpy())
        seg = v["segment"].to_numpy()
        seg_i = np.array([W.SEGMENTS.index(x) for x in seg])
        reg_i = np.array([W.REGIONS.index(r) for r in v["region"]])
        base = W.listing_log_multiplier(
            segment=seg, true_price_position=s["price_ask"] / v["fair_price_true"].to_numpy() - 1,
            photo_quality=s["photo_quality_score"], angle_coverage=s["angle_coverage"],
            photo_count=s["photo_count"], missing_specs=s["missing_specs_count"],
            has_inspection=s["has_inspection_report"], has_warranty=v["has_warranty_info"].to_numpy(),
            clutter=s["background_clutter"], age_months=v["age_months"].to_numpy(),
            mileage=v["mileage"].to_numpy()) + d["demand_frailty"].to_numpy() \
            + (v["frailty"].to_numpy() if vehicle_frailty else 0.0)
        cum = np.zeros(len(state))
        doy_table = (self.world.start + pd.to_timedelta(np.arange(len(self.world.supply)), unit="D")).day_of_year.to_numpy()
        for k in range(1, days + 1):
            cal = np.minimum(c0 + k - 1, len(self.world.supply) - 1)
            lm = base + W.season_effect(doy_table[cal]) + W.segment_trend(seg, self.snapshot_idx - cal) \
                + W.supply_effect(self.world.supply[cal, reg_i, seg_i])
            cum += (W.baseline_cumhaz(age + k) - W.baseline_cumhaz(age + k - 1)) * np.exp(lm)
        return 1.0 - np.exp(-cum)

    def effect(self, state: pd.DataFrame, as_of, action: str, *, days: int = 30) -> np.ndarray:
        """True effect of doing ``action`` today on P(retail sale within ``days``)."""
        return self.p_sale_within(state, as_of, days=days, action=action) - self.p_sale_within(state, as_of, days=days)
