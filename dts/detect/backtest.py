"""Rolling-origin backtest of every survival model on the production task.

    python -m dts.detect.backtest                 # writes models/v2/backtest.json

For each origin date C (``detect.backtest_origins``):

1. Fit every model on data visible before C (``build_training``).
2. Score every vehicle *on the lot* at C from its current age; this is what
   the service does every morning. (v1 evaluated from the list date on a
   random split, an easier task that is not the production one.)
3. Compare with what happened over the next 60 days: retail sale is the
   event; wholesale and the end of follow-up censor it.

Metrics per model and origin: Uno C (tau = 60 d), IBS over days 1-60, decile
calibration of P(retail sale in 30 d), D-calibration p-value, 80% interval
coverage, and stall precision/recall/AP for "no retail sale in 30 days".
The recalibrator is fitted on origin k-1 and applied to origin k only, so its
benefit is measured out of time. The selection rule is fixed before results:
lowest mean IBS among shippable models, tie broken by C.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config
from dts.data import load_tables
from dts.detect import metrics as X
from dts.detect.calibrate import HazardPowerRecalibrator, SurvivalRecalibrator
from dts.detect.models import ALL_MODELS, SHIPPABLE, snapshot_rows
from dts.features import build_training, inventory_state, residual_outcomes


def code_digest() -> str:
    """Hash of every dts/*.py file, so a cached backtest is never reused after a code change."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()

OUT = PROJECT_ROOT / "models" / "v2" / "backtest.json"
# Fixed before the competing-risk model's results were seen (v2.1). The v2.0 rule was
# "lowest mean IBS"; IBS scores the retail curve with wholesale censored, while the
# product's decision quantity is P(no retail sale in 30 days) with wholesale counted
# as no sale, so that quantity's Brier score now breaks near-ties in IBS.
SELECTION_IBS_TOLERANCE = 0.01
SELECTION_RULE = ("among shippable models with mean IBS within 1% of the best, lowest mean 30-day stall "
                  "Brier score (wholesale counted as no retail sale); tie -> lower IBS")


def make_model(name: str, cfg):
    """``pem_gbm`` is the structural (what-if) model, so it uses ``detect.structural_gbm``."""
    interval = int(cfg.get("detect", "interval_days"))
    if name == "pem_gbm":
        return ALL_MODELS[name](cfg.get("detect", "structural_gbm"), interval_days=interval)
    if name in ("landmark_pem_gbm", "landmark_cr_gbm"):
        return ALL_MODELS[name](cfg.get("detect", "gbm"), interval_days=interval)
    return ALL_MODELS[name]()


def structural_model(cfg):
    return make_model("pem_gbm", cfg)


def no_retail_probability(model, state: pd.DataFrame, surv: np.ndarray, window: int = 30) -> np.ndarray:
    """P(no retail sale within ``window`` days). A competing-risk model counts a likely
    wholesale as "no retail sale"; other models only have the retail curve."""
    if hasattr(model, "curves"):
        return 1.0 - model.curves(state, window)["cif_retail"][:, window]
    return surv[:, window]


def evaluate(surv: np.ndarray, out: pd.DataFrame, horizon: int, threshold: float, window: int = 30,
             p_no_retail: np.ndarray | None = None) -> dict:
    t, e = out["residual_days"].to_numpy(float), out["retail_event"].to_numpy(bool)
    grid = np.arange(1, horizon + 1)
    known = (t > window) | (t <= window) & (e | out["wholesaled"].to_numpy(bool))
    no_sale = ~((t <= window) & e)
    p_nr = surv[:, window] if p_no_retail is None else np.asarray(p_no_retail, float)
    flag = p_nr >= threshold
    yk, fk = no_sale[known], flag[known]
    pk = p_nr[known]
    dcal = X.d_calibration(X.pit_values(surv, t), e)
    bins = np.clip((pk * 10).astype(int), 0, 9)
    dec = [(abs(pk[bins == b].mean() - yk[bins == b].mean()), (bins == b).sum()) for b in range(10) if (bins == b).any()]
    return {
        "n": int(len(t)),
        "uno_c_tau60": round(X.uno_c(t, e, 1 - surv[:, window], horizon), 4),
        "ibs_1_60": round(X.integrated_brier(t, e, surv[:, 1:horizon + 1], grid), 4),
        "calibration_mae_30d": round(X.calibration_at(t, e, surv[:, window], window)["weighted_mae"], 4),
        "d_calibration_p": round(dcal["p_value"], 4),
        "coverage_80": round(dcal["central_80_coverage"], 4),
        "stall_flag_rate": round(float(flag.mean()), 4),
        "stall_precision": round(float(yk[fk].mean()) if fk.any() else float("nan"), 4),
        "stall_recall": round(float(fk[yk].mean()) if yk.any() else float("nan"), 4),
        "stall_base_rate": round(float(yk.mean()), 4),
        "stall_ap": round(X.average_precision(yk, pk), 4),
        # Proper score of the decision quantity: P(no retail sale in 30 d), wholesale counted as no sale.
        "stall_brier": round(float(np.mean((pk - yk) ** 2)), 4),
        "stall_calibration_mae": round(float(sum(a * n for a, n in dec) / max(sum(n for _, n in dec), 1)), 4),
        "threshold_sweep": [
            {"threshold": th, "flag_rate": round(float((p_nr >= th).mean()), 4),
             "precision": round(float(yk[pk >= th].mean()) if (pk >= th).any() else float("nan"), 4),
             "recall": round(float((pk >= th)[yk].mean()) if yk.any() else float("nan"), 4)}
            for th in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)],
    }


def run(cfg=None, tables=None, models: tuple[str, ...] | None = None, out_path: Path = OUT,
        origins: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    tables = tables or load_tables()
    horizon = int(cfg.get("detect", "eval_horizon_days"))
    thr = float(cfg.get("stall", "no_sale_probability_threshold"))
    snapshot = pd.Timestamp(cfg.get("simulation", "snapshot_date"))
    names = models or tuple(n for n in ALL_MODELS)
    import importlib.util

    if importlib.util.find_spec("sksurv") is None:      # GPL benchmark only; never imported otherwise
        names = tuple(n for n in names if n != "static_rsf_benchmark_only")
    from dts.data import fingerprint

    results: dict = {"origins": [], "models": list(names), "horizon_days": horizon, "threshold": thr,
                     "data_fingerprint": fingerprint(tables), "config_sha256": cfg.digest,
                     "code_sha256": code_digest()}
    prev: dict[str, tuple] = {}
    for origin in origins or cfg.get("detect", "backtest_origins"):
        c = pd.Timestamp(origin)
        until = min(c + pd.Timedelta(days=horizon - 1), snapshot)
        pp, ctx, summary = build_training(tables, c, interval_days=int(cfg.get("detect", "interval_days")),
                                          lookback_days=int(cfg.get("detect", "training_lookback_days")))
        snap = snapshot_rows(tables, summary, pp)
        inv = inventory_state(tables, c, ctx)
        out = residual_outcomes(tables, inv, c, until)
        row = {"origin": origin, "observe_until": str(until.date()), "n_train_rows": int(len(pp)), "metrics": {}}
        for name in names:
            t0 = time.time()
            model = make_model(name, cfg)
            model = model.fit(pp if getattr(model, "person_period", False) else snap, ctx.categories)
            surv = model.survival(inv, horizon + 1)[:, :horizon + 1]
            p_nr = no_retail_probability(model, inv, surv)
            m = evaluate(surv, out, horizon, thr, p_no_retail=p_nr)
            m["fit_and_score_seconds"] = round(time.time() - t0, 1)
            if name in prev:
                p_surv, p_out = prev[name]
                pt, pe = p_out["residual_days"].to_numpy(), p_out["retail_event"].to_numpy()
                iso = SurvivalRecalibrator().fit(p_surv, pt, pe)
                m["recalibrated"] = evaluate(iso.transform(surv), out, horizon, thr)
                pw = HazardPowerRecalibrator().fit(p_surv, pt, pe)
                m["recalibrated_power"] = evaluate(pw.transform(surv), out, horizon, thr)
                m["recalibrated_power"]["params"] = {"a": round(pw.a, 4), "b": round(pw.b, 4)}
            prev[name] = (surv, out)
            row["metrics"][name] = m
            print(f"{origin} {name:28s} C={m['uno_c_tau60']:.3f} IBS={m['ibs_1_60']:.4f} "
                  f"cal={m['calibration_mae_30d']:.3f} prec={m['stall_precision']:.3f} rec={m['stall_recall']:.3f}", flush=True)
        results["origins"].append(row)
    results["summary"] = summarize(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    return results


def summarize(results: dict) -> dict:
    summary = {}
    for name in results["models"]:
        rows = [o["metrics"][name] for o in results["origins"] if name in o["metrics"]]
        keys = ("uno_c_tau60", "ibs_1_60", "calibration_mae_30d", "coverage_80", "stall_precision",
                "stall_recall", "stall_ap", "stall_flag_rate", "stall_brier", "stall_calibration_mae")
        s = {k: round(float(np.nanmean([r[k] for r in rows])), 4) for k in keys}
        s["d_calibration_pass_share"] = round(float(np.mean([r["d_calibration_p"] > 0.05 for r in rows])), 3)
        rec = [r["recalibrated"] for r in rows if "recalibrated" in r]
        if rec:
            s["recalibrated_calibration_mae_30d"] = round(float(np.mean([r["calibration_mae_30d"] for r in rec])), 4)
            pw = [r["recalibrated_power"] for r in rows if "recalibrated_power" in r]
            s["power_recalibrated_calibration_mae_30d"] = round(float(np.mean([r["calibration_mae_30d"] for r in pw])), 4)
            s["power_recalibrated_ibs_1_60"] = round(float(np.mean([r["ibs_1_60"] for r in pw])), 4)
            s["power_recalibration_wins"] = int(sum(r2["calibration_mae_30d"] < r1["calibration_mae_30d"]
                                                    for r1, r2 in zip(rows[1:], pw)))
            s["raw_calibration_mae_30d_same_origins"] = round(float(np.mean([r["calibration_mae_30d"] for r in rows[1:]])), 4)
        s["_origins"] = [o["origin"] for o in results["origins"] if name in o["metrics"]]
        summary[name] = s
    km = summary.get("marginal_km", {}).get("ibs_1_60")
    shippable = [n for n in results["models"] if n in SHIPPABLE]
    if not shippable:
        return summary
    best_ibs = min(summary[n]["ibs_1_60"] for n in shippable)
    near = [n for n in shippable if summary[n]["ibs_1_60"] <= best_ibs * (1 + SELECTION_IBS_TOLERANCE)]
    best = min(near, key=lambda n: (summary[n]["stall_brier"], summary[n]["ibs_1_60"]))
    summary["_selection"] = {"rule": SELECTION_RULE, "candidates_within_ibs_tolerance": near,
                             "selected": best, "ibs_ratio_to_km": round(summary[best]["ibs_1_60"] / km, 4) if km else None}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Rolling-origin backtest")
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    res = run(models=tuple(a.models) if a.models else None)
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
