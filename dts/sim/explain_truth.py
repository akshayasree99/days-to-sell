"""Ground truth for per-car explanations (validation only; never imported by the service).

For a stalled car and one of its quick-selling peers, the *true* reason for the
gap is known in the simulator: the listing part of the true log hazard is a
known function of the car's state (``world.listing_log_multiplier``), plus the
market (supply, season) and the dealer's demand frailty. Taking each of the
five explanation groups from the car or from the peer gives 32 hybrid cars;
their true log hazards give exact group Shapley values in the same "who makes
the car slower" direction as ``dts.explain.contrast``. The vehicle's own hidden
frailty belongs to no group (no explanation can see it) and is left out.

``compare`` scores the model's explanation against this truth: does the model
name the true main driver (top-1 agreement), and do the two rank the five
groups alike (Spearman)? Results are reported by reliability label, which
checks that the label means something.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dts.explain.contrast import GROUPS, _shapley_weights
from dts.sim import world as W


def _doy(month_sin: np.ndarray, month_cos: np.ndarray) -> np.ndarray:
    ang = np.mod(np.arctan2(month_sin, month_cos), 2 * np.pi)
    return ang / (2 * np.pi) * 365.25


def _true_log_hazard(df: pd.DataFrame, fair: np.ndarray, dealer_frailty: np.ndarray) -> np.ndarray:
    return (W.listing_log_multiplier(
        segment=df["segment"].to_numpy(), true_price_position=df["price_ask"].to_numpy(float) / fair - 1,
        photo_quality=df["photo_quality_score"].to_numpy(float), angle_coverage=df["angle_coverage"].to_numpy(float),
        photo_count=df["photo_count"].to_numpy(float), missing_specs=df["missing_specs_count"].to_numpy(float),
        has_inspection=df["has_inspection_report"].to_numpy(float) > 0.5,
        has_warranty=df["has_warranty_info"].to_numpy(float) > 0.5,
        clutter=df["background_clutter"].to_numpy(float), age_months=df["age_months"].to_numpy(float),
        mileage=df["mileage"].to_numpy(float))
        + W.supply_effect(df["market_days_supply"].to_numpy(float))
        + W.season_effect(_doy(df["month_sin"].to_numpy(float), df["month_cos"].to_numpy(float)))
        + dealer_frailty)


# Which raw columns each explanation group swaps (truth side). Price travels as a ratio to the true fair price.
TRUTH_COLUMNS = {
    "photo": ("photo_quality_score", "angle_coverage", "photo_count", "background_clutter"),
    "listing": ("missing_specs_count", "spec_completeness_pct", "has_inspection_report", "has_warranty_info"),
    "price": ("_price_ratio",),
    "market": ("market_days_supply", "month_sin", "month_cos", "_dealer_frailty"),
    "vehicle": ("segment", "age_months", "mileage", "_fair"),
}


def true_group_shapley(car: pd.DataFrame, peer: pd.DataFrame, world) -> np.ndarray:
    """(pairs, 5) exact Shapley values of the true slowness (-log hazard) gap, car vs peer."""
    v = world.vehicles.set_index("vehicle_id")
    dl = world.dealers.set_index("dealer_id")["demand_frailty"]

    def prep(df):
        d = df.reset_index(drop=True).copy()
        d["_fair"] = v.loc[d["vehicle_id"], "fair_price_true"].to_numpy(float)
        d["_price_ratio"] = d["price_ask"].to_numpy(float) / d["_fair"]
        d["_dealer_frailty"] = dl.loc[d["dealer_id"]].to_numpy(float)
        return d

    c, p = prep(car), prep(peer)
    n_g = len(GROUPS)
    masks = np.arange(1 << n_g)
    vals = np.empty((len(c), len(masks)))
    for mi, mask in enumerate(masks):
        h = p.copy()
        for g, name in enumerate(GROUPS):
            if mask & (1 << g):
                for col in TRUTH_COLUMNS[name]:
                    h[col] = c[col].to_numpy()
        h["price_ask"] = h["_price_ratio"] * h["_fair"]
        vals[:, mi] = -_true_log_hazard(h, h["_fair"].to_numpy(float), h["_dealer_frailty"].to_numpy(float))
    w = _shapley_weights(n_g)
    with_g = np.stack([vals[:, masks | (1 << g)] for g in range(n_g)], axis=2)
    return ((with_g - vals[:, :, None]) * w[None, :, :]).sum(axis=1)


def compare(units: pd.DataFrame, pool: pd.DataFrame, peers: list[dict], explanations: list[dict], world) -> dict:
    """Model explanations vs truth: top-1 agreement and rank correlation, overall and by reliability label."""
    rows = []
    for i, (p, e) in enumerate(zip(peers, explanations)):
        if not e.get("n_peers"):
            continue
        car = units.iloc[[i] * len(p["peer_rows"])]
        peer = pool.iloc[p["peer_rows"]]
        truth = true_group_shapley(car, peer, world).mean(0)
        model = np.array([e["group_days"][g] for g in GROUPS])
        rows.append({"reliability": e["reliability"], "tier": e["tier"],
                     "top_agree": int(np.argmax(model) == np.argmax(truth)),
                     "true_top": GROUPS[int(np.argmax(truth))],
                     "spearman": float(spearmanr(model, truth).statistic) if np.ptp(model) > 0 and np.ptp(truth) > 0 else np.nan,
                     "sign_agree": float(np.mean(np.sign(model[np.abs(truth) > 0.05]) == np.sign(truth[np.abs(truth) > 0.05])))
                     if (np.abs(truth) > 0.05).any() else np.nan})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n": 0}
    # Chance baseline: always naming the most frequent true driver.
    base = float(df["true_top"].value_counts(normalize=True).iloc[0])

    def summ(d):
        return {"n": int(len(d)), "top1_agreement": round(float(d["top_agree"].mean()), 3),
                "mean_spearman": round(float(d["spearman"].mean()), 3),
                "sign_agreement": round(float(d["sign_agree"].mean()), 3)}

    return {**summ(df), "baseline_most_common_driver": round(base, 3),
            "uniform_chance": round(1 / len(GROUPS), 3),
            "by_reliability": {k: summ(g) for k, g in df.groupby("reliability")},
            "by_tier": {k: summ(g) for k, g in df.groupby("tier")}}


__all__ = ["true_group_shapley", "compare", "math"]
