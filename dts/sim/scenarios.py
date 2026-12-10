"""Stress worlds: re-run Detect and Fix validation where the simulator's own assumptions break.

    python -m dts.sim.scenarios                 # all scenarios -> models/v2/stress.json
    python -m dts.sim.scenarios --only hidden_confounding

Every v2 result is measured against a simulator the same team wrote, so a
method could look good only because it matches the simulator's assumptions.
Each scenario below changes one assumption the v2 methods rely on, with the
configuration and gates *frozen* (nothing is re-tuned per scenario):

* ``confirmatory_seed2027``  base mechanics, a seed never used during development
* ``hidden_confounding``     dealers act on demand the data cannot see (violates
                             no-unmeasured-confounding for the causal estimates)
* ``weak_effects``           true task effects halved (tests false comfort near the bar)
* ``exponential_baseline``   constant baseline hazard and a longer scale (a
                             different time-on-lot shape from the one tuned on)
* ``weak_lead_signal``       leads barely track demand (removes the strongest
                             risk feature's information)
* ``null_effects``           tasks do nothing at all: the effect gates must
                             switch every task off, and nothing may be queued
* ``no_market_feed``         no external market-supply feed: the fallback from
                             the group's own stock (``dts.adapters``) replaces it
* ``weekly_snapshots``       the source system keeps only weekly listing
                             snapshots: events are rebuilt by ``dts.adapters``
                             with dates rounded to the next snapshot

Synthetic only; nothing here is imported by the service.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config
from dts.sim import world as W

SCENARIOS: dict[str, dict] = {
    "confirmatory_seed2027": {"seed": 2027, "world": {}},
    "hidden_confounding": {"seed": 42, "world": {"POLICY_HIDDEN_FRAILTY": 0.8}},
    "weak_effects": {"seed": 42, "world": {"QUALITY_STRENGTH": 0.475, "ANGLE_EFFECT": 0.025,
                                           "PHOTO_COUNT_EFFECT": 0.11, "MISSING_SPEC_EFFECT": -0.045,
                                           "INSPECTION_EFFECT_OLD": 0.16, "INSPECTION_EFFECT_NEW": 0.025}},
    "exponential_baseline": {"seed": 42, "world": {"WEIBULL_SHAPE": 1.0, "WEIBULL_SCALE_DAYS": 70.0}},
    "weak_lead_signal": {"seed": 42, "world": {"LEADS_SENSITIVITY": 0.3}},
    "null_effects": {"seed": 42, "world": {"QUALITY_STRENGTH": 0.0, "ANGLE_EFFECT": 0.0, "PHOTO_COUNT_EFFECT": 0.0,
                                           "CLUTTER_EFFECT": 0.0, "MISSING_SPEC_EFFECT": 0.0,
                                           "INSPECTION_EFFECT_OLD": 0.0, "INSPECTION_EFFECT_NEW": 0.0}},
    "no_market_feed": {"seed": 42, "world": {}, "transform": "own_inventory_supply"},
    "weekly_snapshots": {"seed": 42, "world": {}, "transform": "weekly_snapshots"},
}


def transform_tables(tables: dict, kind: str | None) -> dict:
    """Degrade the observed tables the way a real source system might (integration stress)."""
    from dts.adapters import events_from_snapshots, market_supply_from_inventory, snapshots_from_events

    if kind is None:
        return tables
    t = dict(tables)
    if kind == "own_inventory_supply":
        dates = pd.date_range(t["market_supply"]["date"].min(), t["market_supply"]["date"].max())
        t["market_supply"] = market_supply_from_inventory(t["vehicles"], t["listing_events"], dates)
    elif kind == "weekly_snapshots":
        ev = t["listing_events"]
        weekly = pd.date_range(ev["event_date"].min(), ev["event_date"].max() + pd.Timedelta(days=7), freq="7D")
        snap = snapshots_from_events(t["vehicles"], ev, weekly)
        # A unit listed between snapshots first appears at the next one; its list date is still known.
        ex = ev[ev["event_type"].isin(("SOLD_RETAIL", "WHOLESALED"))][["vehicle_id", "event_date", "event_type"]]
        ex = ex.rename(columns={"event_date": "exit_date", "event_type": "exit_type"})
        listed = ev[ev["event_type"] == "LISTED"].merge(t["vehicles"][["vehicle_id", "list_date"]], on="vehicle_id")
        new = events_from_snapshots(snap, ex, listed)
        t["listing_events"] = new[new["event_date"] <= ev["event_date"].max()].reset_index(drop=True)
    else:
        raise ValueError(kind)
    return t
OUT = PROJECT_ROOT / "models" / "v2" / "stress.json"


@contextlib.contextmanager
def patched_world(overrides: dict):
    """Temporarily change world constants (used by both the simulator and the oracle)."""
    old = {k: getattr(W, k) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(W, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(W, k, v)


def run_scenario(name: str, cfg=None) -> dict:
    from dts.data import load_tables
    from dts.detect import backtest as BT
    from dts.fix import validate as FV
    from dts.sim.oracle import Oracle
    from dts.sim.simulator import run as simulate, summarize

    cfg = cfg or load_config()
    spec = SCENARIOS[name]
    base = PROJECT_ROOT / "data" / "v2" / "scenarios" / name
    t0 = time.time()
    with patched_world(spec["world"]):
        sim = simulate(cfg, seed=spec["seed"], raw_dir=base / "raw", truth_dir=base / "truth")
        tables = transform_tables(load_tables(base / "raw"), spec.get("transform"))
        origins = cfg.get("detect", "backtest_origins")[-2:]
        bt = BT.run(cfg, tables, models=(FV.risk_model_name(), "marginal_km"), origins=origins,
                    out_path=base / "backtest.json")
        fix = FV.run(cfg, tables, oracle=Oracle(cfg, truth_dir=base / "truth"), out_path=base / "fix_validation.json")
    sel = FV.risk_model_name()
    s = bt["summary"]
    return {"scenario": name, "seed": spec["seed"], "world_overrides": spec["world"], "transform": spec.get("transform"),
            "data": summarize(sim),
            "detect": {k: s[sel][k] for k in ("uno_c_tau60", "ibs_1_60", "calibration_mae_30d", "stall_brier",
                                              "stall_calibration_mae", "stall_precision", "stall_recall",
                                              "coverage_80")},
            "detect_km": {k: s["marginal_km"][k] for k in ("uno_c_tau60", "ibs_1_60", "stall_brier")},
            "fix": {p: {k: v for k, v in r.items() if k in ("queued_tasks", "false_comfort_rate", "recall_of_worthwhile_tasks",
                                                             "net_value_usd")}
                    for p, r in fix["policies"].items()},
            "fix_share_of_oracle_value": {p: (round(r["net_value_usd"] / fix["policies"]["oracle"]["net_value_usd"], 3)
                                              if fix["policies"]["oracle"]["net_value_usd"] else None)
                                          for p, r in fix["policies"].items()},
            "true_ate": fix.get("true_mean_effect_by_task"),
            "effect_estimates": {t: e["ate"] for t, e in fix.get("effect_estimates", {}).items()},
            "effect_gate_enabled": _effect_gates(cfg, tables),
            "explanation_accuracy": {k: v for k, v in fix.get("explanation_accuracy", {}).items() if not isinstance(v, dict)},
            "seconds": round(time.time() - t0, 1)}


def _effect_gates(cfg, tables) -> dict:
    """Would the build enable each task in this world? (same effect gate as ``dts.pipeline.build``, 2 placebo reps)."""
    from dts.features import build_training
    from dts.fix.actions import TASKS
    from dts.fix.effects import build_trials, fit_effect_model, trial_kwargs
    from dts.serve.bundle import effect_gates

    as_of = pd.Timestamp(cfg.get("simulation", "snapshot_date")) + pd.Timedelta(days=1)
    _, ctx, _ = build_training(tables, as_of)
    card = {}
    for task in TASKS:
        m = fit_effect_model(build_trials(tables, ctx, task, **trial_kwargs(cfg)), ctx.categories, task, placebo_reps=2)
        card[task] = {"ate": m.ate, "placebo": m.placebo, "diagnostics": m.diagnostics}
    return {t: g["enabled"] for t, g in effect_gates(card, cfg).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stress-test v2 in worlds that break the simulator's assumptions")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = a.only or list(SCENARIOS)
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    for n in names:
        r = run_scenario(n)
        prev[n] = r
        print(json.dumps(r, indent=1, default=float), flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(prev, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()


__all__ = ["SCENARIOS", "patched_world", "run_scenario", "np", "pd"]
