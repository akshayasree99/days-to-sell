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
}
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
        tables = load_tables(base / "raw")
        origins = cfg.get("detect", "backtest_origins")[-2:]
        bt = BT.run(cfg, tables, models=(FV.risk_model_name(), "marginal_km"), origins=origins,
                    out_path=base / "backtest.json")
        fix = FV.run(cfg, tables, oracle=Oracle(cfg, truth_dir=base / "truth"), out_path=base / "fix_validation.json")
    sel = FV.risk_model_name()
    s = bt["summary"]
    return {"scenario": name, "seed": spec["seed"], "world_overrides": spec["world"],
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
            "seconds": round(time.time() - t0, 1)}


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
