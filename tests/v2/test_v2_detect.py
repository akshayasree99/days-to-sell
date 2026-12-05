"""Metrics (cross-checked against scikit-survival), models, calibration and stall signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dts.detect import metrics as X
from dts.detect.calibrate import SurvivalRecalibrator
from dts.detect.models import LandmarkPEMGradientBoosting, PEMGradientBoosting
from dts.detect.stall import stall_signals
from dts.features import build_training, inventory_state

rng = np.random.default_rng(3)


def _censored(n=400):
    risk = rng.normal(size=n)
    t_event = rng.exponential(30 * np.exp(-risk))
    t_cens = rng.uniform(5, 90, n)
    t = np.minimum(t_event, t_cens) + 0.1           # continuous: no event/censoring ties
    return t, t_event <= t_cens, risk


def test_uno_c_matches_scikit_survival():
    sksurv = pytest.importorskip("sksurv.metrics")  # dev-only GPL cross-check, never shipped
    t, e, risk = _censored()
    y = np.array(list(zip(e, t)), dtype=[("e", bool), ("t", float)])
    ref = sksurv.concordance_index_ipcw(y, y, risk, tau=60)[0]
    assert abs(X.uno_c(t, e, risk, 60) - ref) < 1e-6


def test_brier_matches_scikit_survival():
    sksurv = pytest.importorskip("sksurv.metrics")
    t, e, risk = _censored()
    s = np.exp(-20 / (30 * np.exp(-risk)))
    y = np.array(list(zip(e, t)), dtype=[("e", bool), ("t", float)])
    ref = sksurv.brier_score(y, y, s[:, None], [20.0])[1][0]
    assert abs(X.brier(t, e, s, 20.0) - ref) < 1e-6


def test_metrics_stay_bounded_under_administrative_censoring():
    """Every unit still on the lot at the end of follow-up is censored on the same day, and some sell that day."""
    n = 500
    t = np.minimum(rng.integers(1, 80, n), 60).astype(float)
    e = (t < 60) | (rng.random(n) < 0.3)
    s = np.tile(np.exp(-np.arange(61) / 40.0), (n, 1))
    grid = np.arange(1, 61)
    assert 0 <= X.integrated_brier(t, e, s[:, 1:], grid) < 1
    assert 0 <= X.uno_c(t, e, rng.random(n), 60) <= 1


def test_d_calibration_accepts_a_true_model():
    n = 3000
    scale = rng.uniform(10, 60, n)
    t_event = rng.exponential(scale)
    c = rng.uniform(0, 120, n)
    t, e = np.minimum(t_event, c), t_event <= c
    grid = np.arange(0, 400)
    surv = np.exp(-grid[None, :] / scale[:, None])
    d = X.d_calibration(X.pit_values(surv, t), e)
    assert d["p_value"] > 0.01 and abs(d["central_80_coverage"] - 0.8) < 0.03


@pytest.fixture(scope="module")
def fitted(world_tables, cfg):
    c = pd.Timestamp("2025-09-01")
    pp, ctx, _ = build_training(world_tables, c)
    gbm = cfg.get("detect", "gbm")
    inv = inventory_state(world_tables, c, ctx)
    return (PEMGradientBoosting(gbm).fit(pp, ctx.categories), LandmarkPEMGradientBoosting(gbm).fit(pp, ctx.categories), inv)


def test_survival_curves_are_valid(fitted):
    structural, risk, inv = fitted
    for m in (structural, risk):
        s = m.survival(inv, 60)
        assert s.shape == (len(inv), 61)
        assert np.allclose(s[:, 0], 1.0) and (np.diff(s, axis=1) <= 1e-12).all() and (s >= 0).all()


def test_landmark_model_refuses_from_listing(fitted):
    _, risk, inv = fitted
    with pytest.raises(ValueError):
        risk.survival(inv, 30, from_age=False)


def test_structural_model_rewards_better_photos(fitted):
    structural, _, inv = fitted
    poor = inv[inv["photo_quality_score"] < 0.5].head(200)
    base = structural.survival(poor, 30)[:, 30]
    better = structural.survival(poor, 30, overrides={"photo_quality_score": np.full(len(poor), 0.9),
                                                      "angle_coverage": np.full(len(poor), 8)})[:, 30]
    assert (better < base).mean() > 0.8          # lower survival = more likely sold within 30 days


def test_recalibration_never_reverses_rankings():
    s = np.sort(rng.uniform(0, 1, (300, 31)), axis=1)[:, ::-1]
    s[:, 0] = 1.0
    t = rng.uniform(1, 40, 300)
    e = rng.random(300) < 0.7
    out = SurvivalRecalibrator().fit(s, t, e).transform(s)
    for col in (7, 14, 30):
        order = np.argsort(s[:, col], kind="stable")
        assert (np.diff(out[order, col]) >= -1e-12).all()
    assert (np.diff(out, axis=1) <= 1e-12).all()


def test_stall_signals():
    surv = np.tile(np.exp(-np.arange(0, 121) / 50.0), (3, 1))
    surv[1] = np.exp(-np.arange(0, 121) / 10.0)
    sig = stall_signals(surv, age_days=np.array([10, 10, 80]), aged_limit_days=np.array([75, 75, 75]), threshold=0.5)
    assert sig["stall_flag"].tolist() == [True, False, True]
    assert sig["fix_eligible"].tolist() == [True, False, True]
    assert sig.loc[2, "p_retail_before_aged_limit"] == 0.0
    assert sig.loc[1, "median_days_remaining"] < sig.loc[0, "median_days_remaining"]


@pytest.fixture(scope="module")
def competing(world_tables, cfg):
    from dts.detect.backtest import make_model

    c = pd.Timestamp("2025-09-01")
    pp, ctx, _ = build_training(world_tables, c)
    return make_model("landmark_cr_gbm", cfg).fit(pp, ctx.categories), inventory_state(world_tables, c, ctx)


def test_competing_risk_curves_are_coherent(competing):
    model, inv = competing
    c = model.curves(inv, 60)
    total = c["cif_retail"] + c["cif_wholesale"] + c["all_cause_survival"]
    assert np.allclose(total, 1.0, atol=1e-9)
    assert (np.diff(c["cif_retail"], axis=1) >= -1e-12).all() and (np.diff(c["cif_wholesale"], axis=1) >= -1e-12).all()
    # A likely wholesale can only lower the chance of a retail sale, never raise it.
    assert (1 - c["cif_retail"] >= c["net_retail_survival"] - 1e-9).all()


def test_wholesale_risk_rises_near_the_aged_limit(competing):
    model, inv = competing
    near = inv.assign(age_days=inv["aged_limit_days"] - 10)
    far = inv.assign(age_days=np.maximum(inv["aged_limit_days"] - 60, 0))
    w_near = model.curves(near, 30)["cif_wholesale"][:, 30].mean()
    w_far = model.curves(far, 30)["cif_wholesale"][:, 30].mean()
    assert w_near > w_far + 0.10


def test_risk_signals_use_competing_risk_probabilities(competing, cfg):
    from dts.detect.stall import risk_signals

    model, inv = competing
    surv, sig = risk_signals(model, inv, cfg, horizon=60)
    cif = model.curves(inv, 60)["cif_retail"]
    assert np.allclose(sig["p_no_sale_30d"], 1 - cif[:, 30])
    assert (sig["fix_eligible"] >= sig["stall_flag"]).all()        # every flagged stall is Fix-eligible


def test_power_recalibrator_preserves_rankings_and_fixes_a_known_distortion():
    from dts.detect.calibrate import HazardPowerRecalibrator

    n = 4000
    scale = rng.uniform(15, 60, n)
    t_event = rng.exponential(scale)
    cens = rng.uniform(5, 90, n)
    t, e = np.minimum(t_event, cens), t_event <= cens
    grid = np.arange(0, 61)
    true = np.exp(-grid[None, :] / scale[:, None])
    biased = np.exp(-0.6 * (grid[None, :] / scale[:, None]) ** 1.2)   # under-predicts sales
    cal = HazardPowerRecalibrator().fit(biased, t, e)
    fixed = cal.transform(biased)
    assert abs(cal.a - 1 / 0.6 ** (1 / 1.2)) < 0.6 and abs(cal.b - 1 / 1.2) < 0.15
    assert np.abs(fixed[:, 30] - true[:, 30]).mean() < np.abs(biased[:, 30] - true[:, 30]).mean() / 2
    order = np.argsort(biased[:, 30], kind="stable")
    assert (np.diff(fixed[order, 30]) >= -1e-12).all()


def test_structural_what_ifs_never_have_the_wrong_sign(world_tables, cfg):
    from dts.detect.backtest import structural_model
    from dts.fix.actions import TASKS, applicable
    from dts.fix.policy import structural_what_if

    c = pd.Timestamp("2025-09-01")
    pp, ctx, _ = build_training(world_tables, c)
    m = structural_model(cfg).fit(pp, ctx.categories)
    inv = inventory_state(world_tables, c, ctx).head(300)
    for task in TASKS:
        u = inv[applicable(inv, task, None)].reset_index(drop=True)
        if len(u):
            dp, _ = structural_what_if(m, u, task)
            assert (dp >= -1e-9).all(), task       # monotone constraints: a listing fix cannot hurt
