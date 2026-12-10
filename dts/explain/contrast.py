"""Contrastive explanation: why is this car slower than comparable cars that sold quickly?

Peers (``select_peers``)
    Candidates are retail-sold cars whose sale happened *before* the scoring
    date (no future peers) within ``explain.peer_lookback_days``, and that sold
    in at most the segment's median days. Similarity is the Gower distance
    (Gower 1971; mixed categorical/numeric, numeric parts range-scaled) on
    vehicle facts only: make, model, trim, segment, region, age, mileage.
    Listing and price fields are never used for matching, because they are
    what the explanation must compare. Tiers widen the search only when a tier
    has too few peers, and always keep the make before dropping it: T1 same
    make, model and trim; T2 same make and model; T3 same make and segment;
    T4 same segment (any make, flagged; never HIGH reliability).

Attribution (``explain_units``)
    Value function: the structural model's expected days to sell from listing
    (restricted mean to ``detect.rmst_horizon_days``) for a hybrid car that
    takes the groups in coalition S from the stalled car and the rest from a
    peer. Five groups (photo, listing, price, market, vehicle) give 32
    coalitions; Shapley values are exact and add up to the days gap. They are
    averaged over peers and come with a peer spread and agreement share, from
    which a reliability label is set. Exact group Shapley values were kept from
    v1 (they beat KernelSHAP for a handful of groups); SHAP's TreeExplainer was
    benchmarked but explains a single tree output, not a contrast in days.

The structural model is a hazard model of the listing *state*; its contrasts
are associations learned from history, not causal effects. Causal effects of
tasks come from ``dts.fix.effects``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dts.features import FEATURE_GROUPS, FEATURES, _exits

MATCH_CATEGORICAL = ("make", "model", "trim", "segment", "region")
MATCH_NUMERIC = ("age_months", "mileage")
GROUPS = ("photo", "listing", "price", "market", "vehicle")


def peer_pool(tables: dict, pp: pd.DataFrame, as_of: pd.Timestamp, lookback_days: int = 365) -> pd.DataFrame:
    """Quick retail sellers with their last listing state before sale (from training rows)."""
    ev = tables["listing_events"]
    ex = _exits(ev[ev["event_date"] < as_of])
    sold = ex[(ex["event_type"] == "SOLD_RETAIL") & (ex["event_date"] >= as_of - pd.Timedelta(days=lookback_days))]
    last = pp.sort_values(["vehicle_id", "week_on_lot"]).groupby("vehicle_id").tail(1)
    pool = last[last["vehicle_id"].isin(sold.index)].copy()
    pool["days_to_sale"] = pool["vehicle_id"].map(sold["day_on_lot"]).to_numpy(float)
    med = pool.groupby("segment")["days_to_sale"].transform("median")
    pool = pool[pool["days_to_sale"] <= med].reset_index(drop=True)
    pool["age_days"] = 0
    return pool


def gower(a: pd.DataFrame, b: pd.DataFrame, ranges: dict[str, float]) -> np.ndarray:
    """Gower distance matrix between rows of ``a`` and rows of ``b`` (vehicle facts only)."""
    d = np.zeros((len(a), len(b)))
    for c in MATCH_CATEGORICAL:
        d += (a[c].astype(str).to_numpy()[:, None] != b[c].astype(str).to_numpy()[None, :])
    for c in MATCH_NUMERIC:
        d += np.abs(a[c].to_numpy(float)[:, None] - b[c].to_numpy(float)[None, :]) / max(ranges[c], 1e-9)
    return d / (len(MATCH_CATEGORICAL) + len(MATCH_NUMERIC))


PEER_TIERS = ("T1_make_model_trim", "T2_make_model", "T3_make_segment", "T4_segment")
NARROW_TIERS = PEER_TIERS[:2]


def select_peers(units: pd.DataFrame, pool: pd.DataFrame, n_peers: int = 8, min_peers: int = 3) -> list[dict]:
    """Nearest quick sellers (Gower), searching the narrowest tier with at least ``min_peers``.

    Tiers always hold the make fixed before widening: same make + model + trim,
    then same make + model, then same make + segment; only then the segment
    across makes (T4, flagged in the output and never labelled HIGH reliability).
    """
    ranges = {c: float(pool[c].max() - pool[c].min()) for c in MATCH_NUMERIC}
    key = lambda df, cols: df[list(cols)].astype(str).agg("|".join, axis=1)  # noqa: E731
    index = {}
    for name, cols in (("T1_make_model_trim", ("make", "model", "trim")), ("T2_make_model", ("make", "model")),
                       ("T3_make_segment", ("make", "segment")), ("T4_segment", ("segment",))):
        k = key(pool, cols)
        index[name] = (cols, {g: idx.to_numpy() for g, idx in pool.groupby(k).groups.items()})
    empty = np.array([], int)
    out = []
    for i in range(len(units)):
        u = units.iloc[[i]]
        chosen = None
        for name in PEER_TIERS:
            cols, groups = index[name]
            cand = groups.get("|".join(str(u[c].iloc[0]) for c in cols), empty)
            if len(cand) >= min_peers:
                dist = gower(u, pool.loc[cand], ranges)[0]
                order = np.argsort(dist, kind="stable")[:n_peers]
                chosen = {"tier": name, "peer_rows": cand[order], "distance": dist[order]}
                break
        out.append(chosen or {"tier": "NONE", "peer_rows": empty, "distance": np.array([])})
    return out


def _shapley_weights(n: int) -> np.ndarray:
    """w[mask, g] = weight of marginal contribution of g joining coalition ``mask``."""
    w = np.zeros((1 << n, n))
    for mask in range(1 << n):
        size = bin(mask).count("1")
        for g in range(n):
            if not mask & (1 << g):
                w[mask, g] = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
    return w


def explain_units(units: pd.DataFrame, pool: pd.DataFrame, peers: list[dict], model, *,
                  horizon: int = 120) -> list[dict]:
    """Exact group Shapley contrasts in expected days to sell, averaged over each unit's peers."""
    n_g = len(GROUPS)
    masks = np.arange(1 << n_g)
    weights = _shapley_weights(n_g)
    car_rows, peer_rows, unit_of, peer_of = [], [], [], []
    for i, p in enumerate(peers):
        for k, r in enumerate(p["peer_rows"]):
            car_rows.append(i)
            peer_rows.append(r)
            unit_of.append(i)
            peer_of.append(k)
    if not car_rows:
        return [{"tier": p["tier"], "n_peers": 0} for p in peers]
    car = units.iloc[np.repeat(car_rows, len(masks))].reset_index(drop=True)
    peer = pool.iloc[np.repeat(peer_rows, len(masks))].reset_index(drop=True)
    mask_rep = np.tile(masks, len(car_rows))
    hybrid = peer[list(FEATURES)].copy()
    for g, name in enumerate(GROUPS):
        take = (mask_rep & (1 << g)) > 0
        for c in FEATURE_GROUPS[name]:
            hybrid.loc[take, c] = car.loc[take, c].to_numpy()
    hybrid["age_days"] = 0
    hybrid["at"] = car["at"].to_numpy()
    surv = model.survival(hybrid, horizon, from_age=False)
    value = np.trapezoid(surv, dx=1.0, axis=1).reshape(len(car_rows), len(masks))
    with_g = np.stack([value[:, masks | (1 << g)] for g in range(n_g)], axis=2)
    phi = ((with_g - value[:, :, None]) * weights[None, :, :]).sum(axis=1)   # (pairs, groups)
    gap = value[:, -1] - value[:, 0]
    results = []
    unit_of = np.asarray(unit_of)
    for i, p in enumerate(peers):
        m = unit_of == i
        if not m.any():
            results.append({"tier": p["tier"], "n_peers": 0})
            continue
        ph = phi[m]
        mean = ph.mean(0)
        top = int(np.argmax(mean))
        agree = float((ph.argmax(1) == top).mean())
        second = float(np.sort(mean)[-2])
        reliability = ("HIGH" if agree >= 0.7 and mean[top] - second >= 2 and m.sum() >= 5 and p["tier"] in NARROW_TIERS
                       else "MEDIUM" if agree >= 0.5 else "LOW")
        results.append({
            "tier": p["tier"], "n_peers": int(m.sum()), "mean_gower": round(float(p["distance"].mean()), 4),
            "days_gap": round(float(gap[m].mean()), 2),
            "car_expected_days": round(float(value[m, -1].mean()), 1),
            "peer_expected_days": round(float(value[m, 0].mean()), 1),
            "group_days": {g: round(float(mean[k]), 2) for k, g in enumerate(GROUPS)},
            "group_days_sd": {g: round(float(ph[:, k].std()), 2) for k, g in enumerate(GROUPS)},
            "top_group": GROUPS[top], "top_group_agreement": round(agree, 3),
            "additivity_error": round(float(np.abs(ph.sum(1) - gap[m]).max()), 6),
            "reliability": reliability,
        })
    return results


def narrative(e: dict) -> str:
    if not e.get("n_peers"):
        return "No comparable quick-selling cars were found; no contrast is shown."
    parts = sorted(e["group_days"].items(), key=lambda kv: -kv[1])
    drivers = [f"{g} (+{d:.0f} days)" for g, d in parts if d >= 1.0][:2]
    text = (f"Compared with {e['n_peers']} similar cars that sold quickly ({e['tier']}), this listing is expected "
            f"to take about {e['days_gap']:.0f} more days.")
    if drivers:
        text += " Most of the gap is associated with " + " and ".join(drivers) + "."
    if e["reliability"] == "LOW":
        text += " Peers disagree on the main driver: treat this explanation as low confidence."
    return text + " These are model associations, not proven causes."
