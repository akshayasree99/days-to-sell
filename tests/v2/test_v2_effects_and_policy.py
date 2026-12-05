"""Causal effect estimation recovers a planted effect; policy gates behave as documented."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dts.features import CATEGORICAL
from dts.fix.effects import TRIAL_FEATURES, aipw_pseudo_outcomes, fit_effect_model
from dts.fix.policy import decision_id, holdout_draw, plan


def _confounded_trials(n=12000, effect=0.10, seed=0):
    """Slow cars (low ``leads_last_week``) are treated more often and sell less: naive comparison is biased."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in TRIAL_FEATURES if c not in CATEGORICAL})
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b"], n)
    appeal = df["leads_last_week"].to_numpy()
    p_treat = 1 / (1 + np.exp(-(-1.0 - 1.2 * appeal)))
    a = (rng.random(n) < p_treat).astype(int)
    p0 = 1 / (1 + np.exp(-(0.0 + 1.0 * appeal)))
    y = (rng.random(n) < np.clip(p0 + effect * a, 0, 1)).astype(int)
    df["treated"], df["outcome"] = a, y
    df["vehicle_id"] = [f"V{i // 3}" for i in range(n)]
    df["dealer_id"] = rng.choice(["D1", "D2", "D3"], n)
    df["week"] = rng.integers(1, 5, n)
    return df, {c: ["a", "b"] for c in CATEGORICAL}


def test_aipw_recovers_planted_effect_under_confounding():
    df, cats = _confounded_trials()
    naive = df.loc[df.treated == 1, "outcome"].mean() - df.loc[df.treated == 0, "outcome"].mean()
    po = aipw_pseudo_outcomes(df, cats)
    est = po.loc[po["overlap"], "gamma"].mean()
    assert naive < 0.02                      # confounding hides the effect
    assert abs(est - 0.10) < 0.035           # doubly robust estimate recovers it


def test_effect_model_reports_gates_placebo_and_lower_bounds():
    df, cats = _confounded_trials(n=9000)
    m = fit_effect_model(df, cats, "TEST", placebo_reps=1)
    assert len(m.gates) == 4 and all(g["lcb"] <= g["effect"] for g in m.gates)
    assert abs(m.placebo["permutation_effect_mean"]) < 0.04
    sc = m.score(df.head(50))
    assert set(sc.columns) >= {"effect_point", "effect_lcb", "effect_group"}


class _Fixed:
    def __init__(self, point, lcb):
        self.point, self.lcb = point, lcb

    def score(self, s):
        n = len(s)
        return pd.DataFrame({"effect_point": np.full(n, self.point), "effect_group": np.ones(n, int),
                             "effect_group_mean": np.full(n, self.point), "effect_lcb": np.full(n, self.lcb)})


class _Flat:
    def survival(self, state, horizon, from_age=True, overrides=None):
        return np.tile(np.linspace(1, 0.5, horizon + 1), (len(state), 1))


class _Responsive:
    """Structural stub: any override makes the car sell faster (survival at 30 d drops by 0.12)."""

    def survival(self, state, horizon, from_age=True, overrides=None):
        s = np.tile(np.linspace(1, 0.5, horizon + 1), (len(state), 1))
        return s - 0.12 * (np.arange(horizon + 1) > 0) if overrides else s


def _cfg_mode(cfg, mode):
    from dts.config import load_config

    return load_config(text=cfg.text.replace("gate_mode: hybrid", f"gate_mode: {mode}"))


def _state(n=200, price_position=0.0):
    return pd.DataFrame({"vehicle_id": [f"V{i}" for i in range(n)], "angle_coverage": 4, "photo_count": 10,
                         "photo_quality_score": 0.5, "background_clutter": 0.4, "missing_specs_count": 2,
                         "spec_completeness_pct": 80.0, "has_inspection_report": 0.0,
                         "price_position": price_position})


def test_policy_gates_on_lower_bound_and_roi(cfg):
    st = _state()
    sig = pd.DataFrame({"stall_flag": [True] * len(st)})
    eff = {"RESHOOT_PHOTOS": _Fixed(0.20, 0.10), "COMPLETE_SPECS": _Fixed(0.05, 0.01),
           "ADD_INSPECTION_REPORT": _Fixed(0.15, 0.12)}
    cfg = _cfg_mode(cfg, "causal_lcb")
    out = plan(st, sig, eff, _Flat(), cfg, cycle_id="2025-W40")
    q = out[out["decision"] == "QUEUE_FIX"]
    assert not out["COMPLETE_SPECS_qualifies"].any()                 # lower bound under +3 points
    assert out["RESHOOT_PHOTOS_qualifies"].all() and out["ADD_INSPECTION_REPORT_qualifies"].all()
    assert q["tasks"].str.startswith("RESHOOT_PHOTOS").all()          # best net value first
    cheap = plan(st, sig, {**eff, "ADD_INSPECTION_REPORT": _Fixed(0.08, 0.06)}, _Flat(), cfg, cycle_id="c")
    assert not cheap["ADD_INSPECTION_REPORT_qualifies"].any()         # $1,500 x 0.06 < $150 cost
    share = (out["decision"] == "HOLDOUT_NO_ACTION").mean()
    assert 0.03 < share < 0.2                                         # ~10% randomized holdout


def test_hybrid_gate_needs_model_uplift_and_causal_evidence(cfg):
    st = _state()
    sig = pd.DataFrame({"stall_flag": [True] * len(st)})
    eff = {"RESHOOT_PHOTOS": _Fixed(0.05, 0.01), "COMPLETE_SPECS": _Fixed(0.05, -0.01),
           "ADD_INSPECTION_REPORT": _Fixed(0.15, 0.12)}
    out = plan(st, sig, eff, _Responsive(), _cfg_mode(cfg, "hybrid"), cycle_id="c")
    assert out["RESHOOT_PHOTOS_qualifies"].all()                    # what-if +0.12: $180 >= cost, causal LCB > 0
    assert out["ADD_INSPECTION_REPORT_qualifies"].all()
    assert not out["COMPLETE_SPECS_qualifies"].any()                # causal lower bound not above zero
    flat = plan(st, sig, eff, _Flat(), _cfg_mode(cfg, "hybrid"), cycle_id="c")
    assert not flat[[c for c in flat.columns if c.endswith("_qualifies")]].any().any()   # no model uplift


def test_policy_routes_price_led_and_not_at_risk(cfg):
    st = _state(price_position=0.08)
    sig = pd.DataFrame({"stall_flag": [True] * 100 + [False] * 100})
    eff = {k: _Fixed(0.01, -0.02) for k in ("RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT")}
    out = plan(st, sig, eff, _Flat(), cfg, cycle_id="c")
    assert set(out["decision"][:100]) == {"REVIEW_PRICE"} and set(out["decision"][100:]) == {"MONITOR"}


def test_holdout_and_decision_ids_are_deterministic():
    assert holdout_draw("V1", "2025-W40", "s") == holdout_draw("V1", "2025-W40", "s")
    assert holdout_draw("V1", "2025-W40", "s") != holdout_draw("V1", "2025-W41", "s")
    assert decision_id("b1", "V1", "2025-10-01") == decision_id("b1", "V1", "2025-10-01")
    assert len(decision_id("b1", "V1", "2025-10-01")) == 20


def test_watch_tier_gets_tasks_but_never_a_manager_review(cfg):
    st = _state(n=200, price_position=0.08)
    sig = pd.DataFrame({"stall_flag": [False] * 200, "fix_eligible": [True] * 100 + [False] * 100})
    good = {"RESHOOT_PHOTOS": _Fixed(0.20, 0.10), "COMPLETE_SPECS": _Fixed(0.05, 0.01),
            "ADD_INSPECTION_REPORT": _Fixed(0.15, 0.12)}
    out = plan(st, sig, good, _Responsive(), _cfg_mode(cfg, "hybrid"), cycle_id="c")
    assert out["decision"][:100].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"]).all()
    assert (out["decision"][100:] == "MONITOR").all()
    none = {k: _Fixed(0.01, -0.02) for k in good}
    out = plan(st, sig, none, _Flat(), _cfg_mode(cfg, "hybrid"), cycle_id="c")
    assert (out["decision"] == "MONITOR").all()                       # WATCH + no task: no review raised
    assert set(out["reason"][:100]) == {"WATCH_NO_QUALIFYING_TASK"}


def test_validation_and_service_share_one_gate():
    import inspect

    from dts.fix import policy, validate

    assert "task_qualifies" in inspect.getsource(validate.run)
    assert "task_qualifies" in inspect.getsource(policy.plan)
    ok, _ = policy.task_qualifies("hybrid", applicable_=np.array([True, True]), whatif=np.array([0.10, 0.10]),
                                  point=np.array([0.0, 0.0]), lcb=np.array([0.01, -0.01]), cost=120.0, value=1500.0,
                                  min_uplift=0.03)
    assert ok.tolist() == [True, False]


def test_capacity_keeps_the_best_tasks_per_dealer():
    from dts.fix.policy import apply_capacity

    out = pd.DataFrame({"decision": ["QUEUE_FIX"] * 6 + ["MONITOR"] * 4, "reason": "", "tasks": "T",
                        "expected_value_usd": [10, 50, 30, 20, 40, 60, 0, 0, 0, 0]})
    dealer = np.array(["A"] * 5 + ["B"] * 5)
    capped = apply_capacity(out, dealer, max_share=0.4)               # 2 tasks per dealer of 5 units
    a = capped[dealer == "A"]
    assert a.loc[a["decision"] == "QUEUE_FIX", "expected_value_usd"].tolist() == [50, 40]
    assert set(capped.loc[capped["reason"] == "TASK_QUALIFIES_BEYOND_DEALER_CAPACITY", "expected_value_usd"]) == {10, 30, 20}
    assert capped.loc[capped["decision"] == "QUEUE_FIX", "priority_rank"].max() <= 2
    uncapped = apply_capacity(out, dealer, max_share=None)
    assert (uncapped["decision"] == "QUEUE_FIX").sum() == 6 and uncapped["priority_rank"].notna().sum() == 6
