"""Censoring-aware evaluation metrics (no GPL dependency).

* ``uno_c``: Uno et al. (2011) IPCW concordance truncated at ``tau``.
* ``brier`` / ``integrated_brier``: Graf et al. (1999) IPCW Brier score.
* ``d_calibration``: Haider et al. (2020) PIT histogram with censored units
  spread uniformly over [0, S(c)]; returns the chi-square p-value, the bin
  masses and the coverage of the central 80% interval.
* ``calibration_at``: decile calibration of P(event by t) against within-bin
  Kaplan-Meier, as a weighted mean absolute error.

``tests/v2/test_v2_detect.py`` cross-checks Uno C and the Brier score against
scikit-survival (a dev-only, GPL dependency that is not shipped).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def km_curve(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier step function: unique times and S just after each time."""
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    ut = np.unique(time)
    at_risk = (len(time) - np.searchsorted(np.sort(time), ut, side="left")).astype(float)
    d = np.bincount(np.searchsorted(ut, time[event]), minlength=len(ut)).astype(float)
    s = np.cumprod(1.0 - np.divide(d, at_risk, out=np.zeros_like(d), where=at_risk > 0))
    return ut, s


def _step_eval(ut: np.ndarray, s: np.ndarray, t: np.ndarray, left: bool = False) -> np.ndarray:
    """Evaluate a right-continuous step function at t (or its left limit)."""
    idx = np.searchsorted(ut, np.asarray(t, float), side="left" if left else "right") - 1
    out = np.where(idx >= 0, s[np.clip(idx, 0, len(s) - 1)], 1.0)
    return out


def censoring_survival(time, event):
    """Reverse Kaplan-Meier estimate of the censoring distribution G.

    At tied times events are taken to precede censorings (they leave the
    censoring risk set first). Weights use the left limit G(T_i-) (Graf et
    al. 1999): with administrative censoring on the last follow-up day the
    right-continuous G(T_i) is 0 there and the weight would explode.
    scikit-survival evaluates G(T_i); the two agree whenever no event time
    ties a censoring time (``tests/v2/test_v2_detect.py`` checks this).
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    ut = np.unique(time)
    at_risk = (len(time) - np.searchsorted(np.sort(time), ut, side="left")).astype(float)
    n_event = np.bincount(np.searchsorted(ut, time[event]), minlength=len(ut)).astype(float)
    n_cens = np.bincount(np.searchsorted(ut, time[~event]), minlength=len(ut)).astype(float)
    at_risk = at_risk - n_event
    ratio = np.divide(n_cens, at_risk, out=np.zeros_like(n_cens), where=n_cens != 0)
    return ut, np.cumprod(1.0 - ratio)


def uno_c(time, event, risk, tau: float) -> float:
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    gt, gs = censoring_survival(time, event)
    g = np.maximum(_step_eval(gt, gs, time, left=True), 1e-8)
    num = den = 0.0
    idx = np.flatnonzero(event & (time < tau))
    for i in idx:
        comp = (time > time[i]) | ((time == time[i]) & ~event)   # censored at the same time outlived it
        w = 1.0 / g[i] ** 2
        den += w * comp.sum()
        num += w * ((risk[comp] < risk[i]).sum() + 0.5 * (risk[comp] == risk[i]).sum())
    return float(num / den) if den > 0 else float("nan")


def brier(time, event, surv_at_t: np.ndarray, t: float, g_curve=None) -> float:
    time, event = np.asarray(time, float), np.asarray(event, bool)
    gt, gs = g_curve or censoring_survival(time, event)
    g_ti = np.maximum(_step_eval(gt, gs, time, left=True), 1e-8)
    g_t = max(float(_step_eval(gt, gs, np.array([t]))[0]), 1e-8)
    s = np.asarray(surv_at_t, float)
    died = (time <= t) & event
    alive = time > t
    return float(np.mean(np.where(died, s ** 2 / g_ti, 0.0) + np.where(alive, (1 - s) ** 2 / g_t, 0.0)))


def integrated_brier(time, event, surv: np.ndarray, grid: np.ndarray) -> float:
    """``surv[:, k]`` is S(grid[k]); trapezoidal integral divided by the range."""
    g_curve = censoring_survival(time, event)
    scores = np.array([brier(time, event, surv[:, k], t, g_curve) for k, t in enumerate(grid)])
    return float(np.trapezoid(scores, grid) / (grid[-1] - grid[0]))


def pit_values(surv: np.ndarray, time: np.ndarray) -> np.ndarray:
    """S_i(T_i) by linear interpolation on the integer day grid (surv[:, d] = S(d))."""
    t = np.clip(np.asarray(time, float), 0, surv.shape[1] - 1)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, surv.shape[1] - 1)
    w = t - lo
    r = np.arange(len(t))
    return (1 - w) * surv[r, lo] + w * surv[r, hi]


def d_calibration(pit: np.ndarray, event: np.ndarray, bins: int = 10) -> dict:
    pit = np.clip(np.asarray(pit, float), 0.0, 1.0)
    event = np.asarray(event, bool)
    edges = np.linspace(0, 1, bins + 1)
    mass = np.zeros(bins)
    for b in range(bins):
        a, c = edges[b], edges[b + 1]
        in_bin = (pit >= a) & (pit < c) if b < bins - 1 else (pit >= a) & (pit <= c)
        mass[b] += (event & in_bin).sum()
        s = pit[~event]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(s > 0, (np.clip(s, a, c) - a) / s, 1.0 if b == 0 else 0.0)
        mass[b] += share.sum()
    n = len(pit)
    expected = n / bins
    chi2 = float(((mass - expected) ** 2 / expected).sum())
    return {"p_value": float(stats.chi2.sf(chi2, bins - 1)), "chi2": chi2,
            "bin_share": (mass / n).round(4).tolist(),
            "central_80_coverage": float(mass[1:-1].sum() / n)}


def calibration_at(time, event, surv_at_t: np.ndarray, t: float, bins: int = 10) -> dict:
    """Decile calibration of predicted P(event by t) vs within-bin KM."""
    p = 1.0 - np.asarray(surv_at_t, float)
    time, event = np.asarray(time, float), np.asarray(event, bool)
    order = np.argsort(p, kind="stable")
    groups = np.array_split(order, bins)
    rows, err, n_tot = [], 0.0, 0
    for k, g in enumerate(groups):
        if len(g) == 0:
            continue
        ut, s = km_curve(time[g], event[g])
        obs = 1.0 - float(_step_eval(ut, s, np.array([t]))[0])
        pred = float(p[g].mean())
        rows.append({"bin": k + 1, "n": int(len(g)), "predicted": round(pred, 4), "observed_km": round(obs, 4)})
        err += len(g) * abs(pred - obs)
        n_tot += len(g)
    return {"weighted_mae": float(err / max(n_tot, 1)), "table": rows}


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score, float), kind="stable")
    hits = y[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((prec * hits).sum() / hits.sum())
