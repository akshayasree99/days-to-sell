"""Turn a conditional survival curve into operational stall signals.

The v1 rule flagged a car when S(age | x) < 0.25, i.e. it had already outlived
75% of comparable cars. That rule looks backwards: it fires late, and it says
nothing about what will happen next. v2 flags on the *forward* question a
used-car manager acts on:

    P(no retail sale in the next 30 days | the car is on the lot today)

and reports, per unit, the probability of a retail sale before the dealer's
aged-unit (wholesale) limit, the expected days remaining and an 80% interval.
The v1 "outlasted peers" number is kept as context only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def first_crossing(surv: np.ndarray, level: float) -> np.ndarray:
    """First day d with S(d) <= level; NaN if the curve never gets there."""
    below = surv <= level
    has = below.any(axis=1)
    return np.where(has, below.argmax(axis=1).astype(float), np.nan)


def stall_signals(surv: np.ndarray, *, age_days: np.ndarray, aged_limit_days: np.ndarray,
                  threshold: float, window: int = 30, outlasted: np.ndarray | None = None,
                  cif_retail: np.ndarray | None = None, cif_wholesale: np.ndarray | None = None,
                  watch_threshold: float | None = None) -> pd.DataFrame:
    """``surv`` is the retail curve (wholesale censored). With a competing-risk model,
    ``cif_retail`` (and ``cif_wholesale``) give the probabilities that count a
    likely wholesale as "no retail sale"; those then drive the stall flag."""
    horizon = surv.shape[1] - 1
    if window > horizon:
        raise ValueError("forward window exceeds the curve horizon")
    rows = np.arange(len(surv))
    left = np.clip(np.asarray(aged_limit_days, float) - np.asarray(age_days, float), 0, horizon).astype(int)
    if cif_retail is not None:
        p_no_sale = 1.0 - cif_retail[:, window]
        p_before_limit = np.where(left > 0, cif_retail[rows, left], 0.0)
    else:
        p_no_sale = surv[:, window]
        p_before_limit = np.where(left > 0, 1.0 - surv[rows, left], 0.0)
    expected = np.trapezoid(surv, dx=1.0, axis=1)
    watch = threshold - 0.15 if watch_threshold is None else float(watch_threshold)
    out = pd.DataFrame({
        "p_no_sale_30d": p_no_sale,
        "p_retail_before_aged_limit": p_before_limit,
        "days_to_aged_limit": left,
        "expected_days_remaining_capped": expected,
        "median_days_remaining": first_crossing(surv, 0.5),
        "days_remaining_p10": first_crossing(surv, 0.9),
        "days_remaining_p90": first_crossing(surv, 0.1),
    })
    if cif_wholesale is not None:
        out["p_wholesale_30d"] = cif_wholesale[:, window]
    out["stall_flag"] = p_no_sale >= threshold
    # Fix considers WATCH-tier cars too: every task is ROI- and evidence-gated, so a
    # wider net raises how many stalling cars get help without adding false alerts.
    out["fix_eligible"] = p_no_sale >= watch
    out["risk_tier"] = np.select([p_no_sale >= threshold + 0.10, p_no_sale >= threshold,
                                  p_no_sale >= watch], ["HIGH", "ELEVATED", "WATCH"], "NORMAL")
    if outlasted is not None:
        out["share_of_comparables_already_sold"] = 1.0 - np.asarray(outlasted, float)
    return out


def risk_signals(model, state: pd.DataFrame, cfg, *, horizon: int | None = None, recalibrator=None,
                 outlasted: np.ndarray | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """One place that turns a risk model + config into (retail curve, stall signals),
    shared by the service, the build and the Fix validation."""
    horizon = int(horizon or cfg.get("detect", "max_horizon_days"))
    window = int(cfg.get("stall", "forward_window_days"))
    cif_r = cif_w = None
    if hasattr(model, "curves"):
        c = model.curves(state, horizon)
        surv, cif_r, cif_w = c["net_retail_survival"], c["cif_retail"], c["cif_wholesale"]
    else:
        surv = model.survival(state, horizon)
    if recalibrator is not None:
        surv = recalibrator.transform(surv)
    watch = cfg.raw.get("fix", {}).get("eligible_min_p_no_sale")
    watch = None if watch is None else float(cfg.get("fix", "eligible_min_p_no_sale"))
    sig = stall_signals(surv, age_days=state["age_days"].to_numpy(), aged_limit_days=state["aged_limit_days"].to_numpy(),
                        threshold=float(cfg.get("stall", "no_sale_probability_threshold")), window=window,
                        outlasted=outlasted, cif_retail=cif_r, cif_wholesale=cif_w, watch_threshold=watch)
    return surv, sig
