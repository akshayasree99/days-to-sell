"""Build, gate, sign and promote a Days-to-Sell bundle.

    python -m dts.pipeline simulate          # synthetic tables (skip with a real extract)
    python -m dts.pipeline backtest          # rolling-origin model comparison
    python -m dts.pipeline build             # fit on everything before the cutoff, gate, sign, promote
    python -m dts.pipeline validate-fix      # synthetic only: Fix policy vs ground truth (seed 42 + seed 11 worlds)
    python -m dts.pipeline ceiling           # synthetic only: best achievable ranking (true hazard)
    python -m dts.pipeline stress            # synthetic only: frozen config in worlds that break the simulator's assumptions
    python -m dts.pipeline all               # every stage above, in order

Signing needs ``DTS_BUNDLE_SIGNING_KEY`` (use ``bundle.TEST_SIGNING_KEY`` only for synthetic demos).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config
from dts.data import fingerprint, load_tables
from dts.detect import backtest as BT
from dts.detect.models import snapshot_rows
from dts.detect.stall import risk_signals
from dts.explain.contrast import peer_pool
from dts.features import build_training, inventory_state
from dts.fix.actions import INFO_ONLY, TASKS
from dts.explain.photos import HeuristicQualityScorer
from dts.fix.effects import build_trials, fit_effect_model, trial_kwargs
from dts.serve import bundle as B

RANGE_FEATURES = ("age_months", "mileage", "price_position", "photo_count", "market_days_supply", "leads_last_week",
                  "spec_completeness_pct")


def _fresh_backtest(tables, cfg) -> dict:
    if BT.OUT.exists():
        res = json.loads(BT.OUT.read_text())
        if res.get("data_fingerprint") == fingerprint(tables) and res.get("config_sha256") == cfg.digest \
                and res.get("code_sha256") == BT.code_digest():
            print("backtest: reusing models/v2/backtest.json (same data, config and code)")
            return res
    return BT.run(cfg, tables)


def model_card(bt: dict) -> dict:
    sel = bt["summary"]["_selection"]["selected"]
    latest = bt["origins"][-1]["metrics"]
    return {"selected_model": sel, "selection_rule": bt["summary"]["_selection"]["rule"],
            "backtest_summary": {k: v for k, v in bt["summary"].items() if not k.startswith("_")},
            "latest_origin": {k: v for k, v in latest[sel].items() if not k.startswith("recalibrated")},
            "km_latest_origin": latest["marginal_km"], "origins": [o["origin"] for o in bt["origins"]],
            "recalibration": recalibration_decision(bt["summary"][sel])}


def recalibration_decision(s: dict) -> dict:
    """Pre-registered: enable the 2-parameter recalibrator only if, out of time, it lowers the
    30-day calibration error on average AND at a majority of origins without raising IBS."""
    raw = s.get("raw_calibration_mae_30d_same_origins")
    pw = s.get("power_recalibrated_calibration_mae_30d")
    wins = s.get("power_recalibration_wins", 0)
    n = max(len(s.get("_origins", [])) - 1, 3)
    enabled = bool(raw is not None and pw is not None and pw < raw and wins * 2 > n
                   and s.get("power_recalibrated_ibs_1_60", 9) <= s["ibs_1_60"])
    return {"enabled": enabled, "method": "hazard_power" if enabled else None,
            "evidence": {"raw_calibration_mae_30d": raw, "isotonic": s.get("recalibrated_calibration_mae_30d"),
                         "hazard_power": pw, "hazard_power_wins": wins},
            "rule": "enable only if out-of-time calibration error improves on average and at most origins, "
                    "without raising IBS"}


def fit_recalibrator(tables, cfg, as_of: pd.Timestamp, name: str):
    """Fit the 2-parameter recalibrator on the most recent fully observed period:
    a model trained before (as_of - 60 d) scores that day's lot; outcomes up to as_of."""
    from dts.detect.calibrate import HazardPowerRecalibrator
    from dts.features import residual_outcomes

    horizon = int(cfg.get("detect", "eval_horizon_days"))
    c = as_of - pd.Timedelta(days=horizon)
    pp, ctx, summary = build_training(tables, c, interval_days=int(cfg.get("detect", "interval_days")),
                                      lookback_days=int(cfg.get("detect", "training_lookback_days")))
    m = BT.make_model(name, cfg)
    m = m.fit(pp if getattr(m, "person_period", False) else snapshot_rows(tables, summary, pp), ctx.categories)
    inv = inventory_state(tables, c, ctx)
    out = residual_outcomes(tables, inv, c, as_of - pd.Timedelta(days=1))
    surv = m.survival(inv, horizon + 1)
    return HazardPowerRecalibrator().fit(surv, out["residual_days"].to_numpy(), out["retail_event"].to_numpy())


def build(cfg=None, tables=None, *, promote_bundle: bool = True, placebo_reps: int | None = None,
          backtest_result: dict | None = None, root=None) -> str:
    cfg = cfg or load_config()
    tables = tables or load_tables()
    t0 = time.time()
    bt = backtest_result or _fresh_backtest(tables, cfg)
    card = model_card(bt)
    card["gates"] = B.evaluate_gates(card, cfg)
    as_of = pd.Timestamp(cfg.get("simulation", "snapshot_date")) + pd.Timedelta(days=1)
    pp, ctx, summary = build_training(tables, as_of, interval_days=int(cfg.get("detect", "interval_days")),
                                      lookback_days=int(cfg.get("detect", "training_lookback_days")))
    name = card["selected_model"]
    risk = BT.make_model(name, cfg)
    risk = risk.fit(pp if getattr(risk, "person_period", False) else snapshot_rows(tables, summary, pp), ctx.categories)
    structural = BT.structural_model(cfg).fit(pp, ctx.categories)
    placebo_reps = int(cfg.get("fix", "placebo_reps")) if placebo_reps is None else placebo_reps
    effects, effect_card = {}, {}
    for task in (*TASKS, *INFO_ONLY):
        trials = build_trials(tables, ctx, task, **trial_kwargs(cfg))
        m = fit_effect_model(trials, ctx.categories, task, placebo_reps=placebo_reps)
        effects[task] = m
        effect_card[task] = {"ate": m.ate, "gates": m.gates, "blp": m.blp, "placebo": m.placebo, "diagnostics": m.diagnostics}
        print(f"effect {task}: ATE {m.ate} placebo {m.placebo['permutation_effect_mean']}", flush=True)
    card["effects"] = effect_card
    card["effect_gates"] = B.effect_gates({k: v for k, v in effect_card.items() if k in TASKS}, cfg)
    recal = None
    if card["recalibration"]["enabled"]:
        recal = fit_recalibrator(tables, cfg, as_of, name)
        card["recalibration"]["params"] = {"a": recal.a, "b": recal.b}
    inv = inventory_state(tables, as_of, ctx)
    _, sig = risk_signals(risk, inv, cfg, recalibrator=recal)
    ref = inv.assign(p_no_sale_30d=sig["p_no_sale_30d"].to_numpy())
    ref = ref.sample(min(len(ref), int(cfg.get("serving", "drift_reference_rows"))), random_state=0)
    ranges = {c: (float(pp[c].quantile(0.005)), float(pp[c].quantile(0.995))) for c in RANGE_FEATURES}
    payload = {
        "config_text": cfg.text, "data_fingerprint": fingerprint(tables), "as_of": str(as_of.date()),
        "context": ctx, "risk_model": risk, "structural_model": structural, "recalibrator": recal,
        "recalibration_enabled": recal is not None, "effect_models": effects, "effect_gates": card["effect_gates"],
        "peer_pool": peer_pool(tables, pp, as_of, int(cfg.get("explain", "peer_lookback_days"))),
        "drift_reference": ref[[c for c in ("price_position", "photo_quality_score", "missing_specs_count",
                                            "market_days_supply", "leads_last_week", "age_days", "mileage",
                                            "p_no_sale_30d")]].reset_index(drop=True),
        "training_ranges": ranges,
        # Serving audits raw photos with this exact scorer; history must be backfilled with it too.
        "photo_scorer": HeuristicQualityScorer(),
    }
    card["photo_scorer"] = "heuristic:" + HeuristicQualityScorer().version
    card["build_seconds"] = round(time.time() - t0, 1)
    version = B.save_bundle(payload, card, root=root)
    print(f"bundle {version}: Detect gates passed={card['gates']['passed']}; "
          f"enabled tasks={[k for k, v in card['effect_gates'].items() if v['enabled']]}")
    if promote_bundle:
        if card["gates"]["passed"]:
            B.promote(version, root=root)
            print(f"promoted {version} to LATEST")
        else:
            print("NOT promoted: Detect gates failed", {k: v for k, v in card["gates"]["checks"].items() if not v["pass"]})
    return version


def main() -> None:
    ap = argparse.ArgumentParser(description="Days-to-Sell v2 pipeline")
    ap.add_argument("stage", choices=["simulate", "backtest", "build", "validate-fix", "ceiling", "stress", "all"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.stage in ("simulate", "all"):
        from dts.sim.simulator import run, summarize

        print(json.dumps(summarize(run(seed=a.seed)), indent=2, default=str))
    if a.stage in ("backtest", "all"):
        BT.run()
    if a.stage in ("build", "all"):
        build()
    if a.stage in ("validate-fix", "all"):
        from dts.fix.validate import run as validate_fix, run_second_world

        validate_fix()
        run_second_world()
    if a.stage in ("ceiling", "all"):
        from dts.sim.ceiling import run as ceiling

        ceiling()
    if a.stage in ("stress", "all"):
        from dts.sim.scenarios import main as stress

        import sys

        sys.argv = sys.argv[:1]
        stress()


if __name__ == "__main__":
    main()


__all__ = ["build", "model_card", "PROJECT_ROOT", "np"]
