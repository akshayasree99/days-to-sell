"""Synthetic-only validation of Fix policies against ground truth.

    python -m dts.fix.validate        # writes models/v2/fix_validation.json (+ the seed-11 world)

At a cutoff with 60 days of follow-up, every Fix-eligible unit (WATCH tier and
up, exactly as the service selects them) and every applicable task is scored
by each policy, and each queued task is checked against the oracle's true
effect on P(retail sale within 30 days). The gates are the service's own
``dts.fix.policy.task_qualifies``, so validation and production cannot drift:

* ``v2_hybrid``          the shipped default: what-if uplift and ROI, plus causal LCB > 0
* ``v2_causal``          ``gate_mode: causal_lcb``: the causal lower bound itself must clear the bar
* ``predictive_whatif``  what-if uplift and ROI only (no causal evidence check)
* ``v1_replica``         v1's rule: static Cox and static RSF both predict >= 5 days saved
* ``oracle``             queue exactly the tasks whose true effect clears the bar and pays (upper bound)

False comfort = a queued task whose true effect is below ``fix.min_uplift_lcb``.
This is ground truth only a simulator has; with real data the randomized
holdout (``fix.holdout_share``) is the measurement.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config
from dts.data import load_tables
from dts.detect.backtest import OUT as BACKTEST_OUT, make_model, structural_model
from dts.detect.models import ALL_MODELS, snapshot_rows
from dts.detect.stall import risk_signals
from dts.features import build_training, inventory_state
from dts.fix.actions import TASKS, applicable, overrides
from dts.fix.effects import build_trials, fit_effect_model, trial_kwargs
from dts.fix.policy import structural_what_if, task_qualifies
from dts.sim.oracle import Oracle

OUT = PROJECT_ROOT / "models" / "v2" / "fix_validation.json"
POLICIES = ("v2_hybrid", "v2_causal", "predictive_whatif", "v1_replica", "oracle")


def risk_model_name() -> str:
    """The risk model the backtest selected (falls back to the competing-risk landmark GBM)."""
    if BACKTEST_OUT.exists():
        return json.loads(BACKTEST_OUT.read_text())["summary"]["_selection"]["selected"]
    return "landmark_cr_gbm"


def _what_if_days(model, state, task, horizon=120):
    base = np.trapezoid(model.survival(state, horizon), dx=1.0, axis=1)
    after = np.trapezoid(model.survival(state, horizon, overrides=overrides(state, task)), dx=1.0, axis=1)
    return base - after


def _policy_report(df: pd.DataFrame, pol: str, min_lcb: float, value: float) -> dict:
    q = df[df[pol]]
    good = df["oracle"]
    return {
        "queued_tasks": int(len(q)),
        "units_with_a_task": int(q["vehicle_id"].nunique()),
        "false_comfort_rate": round(float((q["true_effect"] < min_lcb).mean()), 4) if len(q) else None,
        # Stricter economic view: the task's true value is below its cost.
        "money_losing_rate": round(float((value * q["true_effect"] < q["cost"]).mean()), 4) if len(q) else None,
        "mean_true_effect_of_queued": round(float(q["true_effect"].mean()), 4) if len(q) else None,
        "expected_extra_sales_in_30d": round(float(q["true_effect"].sum()), 2),
        "task_cost_usd": round(float(q["cost"].sum()), 0),
        "net_value_usd": round(float((value * q["true_effect"] - q["cost"]).sum()), 0),
        "recall_of_worthwhile_tasks": round(float(df.loc[good, pol].mean()), 4) if good.any() else None,
    }


def run(cfg=None, tables=None, as_of: str = "2025-10-31", oracle: Oracle | None = None, out_path=OUT) -> dict:
    cfg = cfg or load_config()
    tables = tables or load_tables()
    c = pd.Timestamp(as_of)
    min_lcb = float(cfg.get("fix", "min_uplift_lcb"))
    value = float(cfg.get("fix", "value_of_sale_within_30d_usd"))
    pp, ctx, summary = build_training(tables, c)
    risk_name = risk_model_name()
    risk = make_model(risk_name, cfg)
    risk = risk.fit(pp if getattr(risk, "person_period", False) else snapshot_rows(tables, summary, pp), ctx.categories)
    structural = structural_model(cfg).fit(pp, ctx.categories)
    snap = snapshot_rows(tables, summary, pp)
    v1_models = {"static_cox": ALL_MODELS["static_cox"]().fit(snap, ctx.categories)}
    try:
        v1_models["static_rsf"] = ALL_MODELS["static_rsf_benchmark_only"]().fit(snap, ctx.categories)
    except ImportError:
        v1_models["static_weibull_aft"] = ALL_MODELS["static_weibull_aft"]().fit(snap, ctx.categories)
    inv = inventory_state(tables, c, ctx)
    _, sig = risk_signals(risk, inv, cfg, horizon=60)
    eligible = sig["fix_eligible"].to_numpy() | sig["stall_flag"].to_numpy()
    units = inv[eligible].reset_index(drop=True)
    tier = sig.loc[eligible, "risk_tier"].to_numpy()
    ev = tables["listing_events"]
    reshot = set(ev[(ev["event_type"] == "PHOTOS_UPDATED") & (ev["event_date"] < c)]["vehicle_id"])
    oracle = oracle or Oracle(cfg)
    frames, estimates = [], {}
    for task in TASKS:
        app = applicable(units, task, units["vehicle_id"].isin(reshot).to_numpy())
        u = units[app].reset_index(drop=True)
        if u.empty:
            continue
        model = fit_effect_model(build_trials(tables, ctx, task, **trial_kwargs(cfg)),
                                 ctx.categories, task, placebo_reps=0)
        estimates[task] = {"ate": model.ate, "naive_difference": model.diagnostics["naive_difference"],
                           "n_treated": model.diagnostics["n_treated"]}
        sc = model.score(u)
        cost = cfg.action_cost(task)
        true = oracle.effect(u, c, task)
        whatif, _ = structural_what_if(structural, u, task)
        point, lcb = sc["effect_point"].to_numpy(), sc["effect_lcb"].to_numpy()
        ones = np.ones(len(u), bool)
        gate = {m: task_qualifies(m, applicable_=ones, whatif=whatif, point=point, lcb=lcb, cost=cost, value=value,
                                  min_uplift=min_lcb)[0] for m in ("hybrid", "causal_lcb", "predictive_whatif")}
        v1_days = {k: _what_if_days(m, u, task) for k, m in v1_models.items()}
        frames.append(pd.DataFrame({
            "vehicle_id": u["vehicle_id"].to_numpy(), "task": task, "cost": cost, "risk_tier": tier[app],
            "true_effect": true, "whatif_effect": whatif, "v2_effect_point": point, "v2_effect_lcb": lcb,
            "v2_hybrid": gate["hybrid"], "v2_causal": gate["causal_lcb"], "predictive_whatif": gate["predictive_whatif"],
            "v1_replica": np.all([d >= 5.0 for d in v1_days.values()], axis=0),
            **{f"v1_days_{k}": d for k, d in v1_days.items()},
            "oracle": (true >= min_lcb) & (value * true >= cost),
        }))
    df = pd.concat(frames, ignore_index=True)
    report = {"as_of": as_of, "risk_model": risk_name,
              "eligible_units": int(len(units)), "flagged_stall_units": int(sig["stall_flag"].sum()),
              "unit_task_pairs": int(len(df)), "min_uplift": min_lcb, "value_per_sale_usd": value,
              "policies": {pol: _policy_report(df, pol, min_lcb, value) for pol in POLICIES}}
    for pol in POLICIES:
        print(pol, report["policies"][pol], flush=True)
    report["v1_mean_predicted_days_saved"] = {k: round(float(df[k].mean()), 2) for k in df.columns if k.startswith("v1_days_")}
    report["true_mean_effect_by_task"] = {t: round(float(df.loc[df.task == t, "true_effect"].mean()), 4) for t in TASKS
                                          if (df.task == t).any()}
    report["by_task"] = {t: {pol: _policy_report(df[df.task == t], pol, min_lcb, value) for pol in POLICIES}
                         for t in TASKS if (df.task == t).any()}
    report["by_tier"] = {str(tr): {pol: _policy_report(df[df.risk_tier == tr], pol, min_lcb, value)
                                   for pol in ("v2_hybrid", "oracle")} for tr in sorted(df["risk_tier"].unique())}
    # Missed worthwhile tasks under the default: which gate stopped them?
    miss = df[df["oracle"] & ~df["v2_hybrid"]]
    report["hybrid_misses_blocked_by"] = {
        "n": int(len(miss)),
        "whatif_below_bar": int((miss["whatif_effect"] < min_lcb).sum()),
        "roi_on_whatif": int(((miss["whatif_effect"] >= min_lcb) & (value * miss["whatif_effect"] < miss["cost"])).sum()),
        "causal_lcb_not_positive": int((miss["v2_effect_lcb"] <= 0).sum()),
    }
    report["effect_estimates"] = estimates
    report["trial_design"] = trial_kwargs(cfg)
    report["explanation_accuracy"] = explanation_accuracy(cfg, tables, pp, structural, units, c, oracle.world)
    print("explanation_accuracy", {k: v for k, v in report["explanation_accuracy"].items() if not isinstance(v, dict)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=float) + "\n")
    df.to_parquet(out_path.with_suffix(".pairs.parquet"), index=False)
    return report


def explanation_accuracy(cfg, tables, pp, structural, units, as_of, world, max_units: int = 400) -> dict:
    """Per-car explanations vs the simulator's true group attribution (``dts.sim.explain_truth``)."""
    from dts.explain.contrast import explain_units, peer_pool, select_peers
    from dts.sim.explain_truth import compare

    pool = peer_pool(tables, pp, as_of, int(cfg.get("explain", "peer_lookback_days")))
    u = units.sample(min(len(units), max_units), random_state=0).reset_index(drop=True)
    peers = select_peers(u, pool, int(cfg.get("explain", "n_peers")), int(cfg.get("explain", "min_peers")))
    exp = explain_units(u, pool, peers, structural, horizon=int(cfg.get("detect", "rmst_horizon_days")))
    return compare(u, pool, peers, exp, world)


def run_second_world(seed: int = 11) -> dict:
    """Same validation on an independent world (different seed), so the policy choice is not tuned to one draw."""
    from dts.sim.simulator import run as simulate

    base = PROJECT_ROOT / "data" / "v2" / f"world_seed{seed}"
    cfg = load_config()
    simulate(cfg, seed=seed, raw_dir=base / "raw", truth_dir=base / "truth")
    return run(cfg, load_tables(base / "raw"), oracle=Oracle(cfg, truth_dir=base / "truth"),
               out_path=PROJECT_ROOT / "models" / "v2" / f"fix_validation_seed{seed}.json")


if __name__ == "__main__":
    run()
    run_second_world()
