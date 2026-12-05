"""Post-deployment monitoring from the service's own logs.

    python -m dts.serve.monitoring --data-dir data/v2/service

* **Lift**: compares P(retail sale within 30 days of the decision) between
  QUEUE_FIX units and the randomized HOLDOUT_NO_ACTION units of the same
  cycles. Because the holdout is randomized among fix-eligible units, the
  difference is an unbiased estimate of the policy's real effect. Reports a
  95% CI and the minimum detectable effect, and marks the result
  ``underpowered`` until the holdout is large enough. Two estimates are
  reported: the plain difference, and a regression-adjusted difference (Lin,
  Ann. Appl. Stat. 2013; the "CUPED" idea) that uses the model's own
  pre-decision forecast P(sale in 30 d) as a covariate. Under randomization
  both are unbiased; the adjusted one has a smaller variance, so the holdout
  reaches a decision sooner. Its status uses the adjusted MDE.
* **Calibration**: compares mean predicted P(no sale in 30 d) with the observed
  share among decided units with 30 days of follow-up.
Decisions whose outcome has not arrived and whose 30-day window is still open
are excluded, not counted as "no sale".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dts.serve.store import read_logs


def _adjusted_lift(y: np.ndarray, treat: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Lin (2013) estimator: OLS of y on T, (x - mean x), T*(x - mean x), HC2 robust SE for T."""
    xc = x - x.mean()
    X = np.column_stack([np.ones_like(y), treat, xc, treat * xc])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    meat = (X * (resid ** 2 / np.maximum(1 - h, 1e-6))[:, None]).T @ X
    cov = bread @ meat @ bread
    return float(beta[1]), float(np.sqrt(max(cov[1, 1], 0.0)))


def confidence_sequence(psi: np.ndarray, alpha: float = 0.05, n_opt: int = 1000) -> tuple[float, float]:
    """Asymptotic (1 - alpha) confidence sequence for the mean of ``psi`` (Waudby-Smith, Arbour,
    Sinha, Kennedy & Ramdas, "Time-uniform central limit theory", 2023). Valid at every look, so
    the lift can be checked weekly and stopped early without inflating the error rate.
    ``n_opt`` is the sample size at which the interval is tightest. Returns (centre, radius)."""
    t = len(psi)
    m, v = float(np.mean(psi)), float(np.var(psi, ddof=1)) if t > 1 else float("inf")
    rho2 = (-2 * np.log(alpha) + np.log(-2 * np.log(alpha) + 1)) / n_opt
    radius = np.sqrt(2 * (t * v * rho2 + 1) / (t ** 2 * rho2) * np.log(np.sqrt(t * v * rho2 + 1) / alpha))
    return m, float(radius)


def lift_report(decisions: pd.DataFrame, outcomes: pd.DataFrame, today: str, window: int = 30,
                holdout_share: float | None = None) -> dict:
    if decisions.empty:
        return {"status": "no decisions"}
    d = decisions.drop_duplicates("decision_id").copy()
    d["as_of"] = pd.to_datetime(d["as_of"])
    mature = d["as_of"] + pd.Timedelta(days=window) <= pd.Timestamp(today)
    o = outcomes.drop_duplicates("decision_id").set_index("decision_id") if not outcomes.empty else pd.DataFrame()
    d = d[mature].copy()
    if o.empty:
        d["sold_30"] = False
    else:
        od = pd.to_datetime(d["decision_id"].map(o["date"]))
        d["sold_30"] = (d["decision_id"].map(o["outcome"]) == "SOLD_RETAIL") & (od <= d["as_of"] + pd.Timedelta(days=window))
    t = d[d["decision"] == "QUEUE_FIX"]["sold_30"].astype(float)
    c = d[d["decision"] == "HOLDOUT_NO_ACTION"]["sold_30"].astype(float)
    out = {"mature_decisions": int(len(d)), "treated_n": int(len(t)), "holdout_n": int(len(c))}
    if len(t) < 2 or len(c) < 2:
        return {**out, "status": "underpowered", "reason": "holdout or treated group too small"}
    p1, p0 = t.mean(), c.mean()
    se = np.sqrt(p1 * (1 - p1) / len(t) + p0 * (1 - p0) / len(c))
    z = stats.norm.ppf(0.975)
    k = z + stats.norm.ppf(0.8)
    pbar = (t.sum() + c.sum()) / (len(t) + len(c))
    mde = k * np.sqrt(pbar * (1 - pbar) * (1 / len(t) + 1 / len(c)))
    res = {**out, "sold_30_treated": round(p1, 4), "sold_30_holdout": round(p0, 4), "lift": round(p1 - p0, 4),
           "ci95": [round(p1 - p0 - z * se, 4), round(p1 - p0 + z * se, 4)], "mde_80pct_power": round(mde, 4)}
    sub = d[d["decision"].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"])]
    if "p_no_sale_30d" in sub and sub["p_no_sale_30d"].notna().all() and len(sub) >= 20:
        y = sub["sold_30"].to_numpy(float)
        tr = (sub["decision"] == "QUEUE_FIX").to_numpy(float)
        est, ase = _adjusted_lift(y, tr, 1.0 - sub["p_no_sale_30d"].to_numpy(float))
        adj_mde = k * ase
        res["adjusted"] = {"lift": round(est, 4), "ci95": [round(est - z * ase, 4), round(est + z * ase, 4)],
                           "mde_80pct_power": round(adj_mde, 4),
                           "variance_reduction": round(1 - (ase / se) ** 2, 3) if se > 0 else None,
                           "method": "Lin 2013 regression adjustment on the pre-decision forecast"}
        mde = min(mde, adj_mde)
    # Always-valid interval on the design-based (Horvitz-Thompson) lift: the holdout share is
    # known by design, so psi_i = y_i * (T_i / pi - (1 - T_i) / (1 - pi)) has mean = lift.
    pi = float(len(t) / (len(t) + len(c))) if holdout_share is None else 1.0 - float(holdout_share)
    if len(sub) >= 20:
        y = sub["sold_30"].to_numpy(float)
        tr = (sub["decision"] == "QUEUE_FIX").to_numpy(float)
        m, r = confidence_sequence(y * (tr / pi - (1 - tr) / (1 - pi)))
        res["always_valid"] = {"lift": round(m, 4), "cs95": [round(m - r, 4), round(m + r, 4)],
                               "excludes_zero": bool(m - r > 0 or m + r < 0),
                               "method": "asymptotic confidence sequence (Waudby-Smith et al. 2023)"}
    res["status"] = "measured" if mde <= 0.05 or res.get("always_valid", {}).get("excludes_zero") else "underpowered"
    return res


def calibration_report(decisions: pd.DataFrame, outcomes: pd.DataFrame, today: str, window: int = 30) -> dict:
    if decisions.empty:
        return {"status": "no decisions"}
    d = decisions.drop_duplicates("decision_id").copy()
    d["as_of"] = pd.to_datetime(d["as_of"])
    d = d[(d["as_of"] + pd.Timedelta(days=window) <= pd.Timestamp(today))
          & (d["decision"] != "QUEUE_FIX")]            # untreated units only: the forecast assumes usual behaviour
    if d.empty:
        return {"status": "no mature untreated decisions"}
    o = outcomes.drop_duplicates("decision_id").set_index("decision_id") if not outcomes.empty else pd.DataFrame()
    if o.empty:
        return {"status": "no outcomes received"}
    od = pd.to_datetime(d["decision_id"].map(o["date"]))
    sold = (d["decision_id"].map(o["outcome"]) == "SOLD_RETAIL") & (od <= d["as_of"] + pd.Timedelta(days=window))
    return {"n": int(len(d)), "mean_predicted_no_sale_30d": round(float(d["p_no_sale_30d"].mean()), 4),
            "observed_no_sale_30d": round(float((~sold).mean()), 4),
            "abs_error": round(abs(float(d["p_no_sale_30d"].mean()) - float((~sold).mean())), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Days-to-Sell monitoring")
    ap.add_argument("--data-dir", type=Path, default=Path("data/v2/service"))
    ap.add_argument("--today", default=str(pd.Timestamp.today().date()))
    a = ap.parse_args()
    dec, out = read_logs(a.data_dir)
    from dts.config import load_config

    share = float(load_config().get("fix", "holdout_share"))
    print(json.dumps({"lift": lift_report(dec, out, a.today, holdout_share=share), "calibration": calibration_report(dec, out, a.today)},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
