"""Sequential multi-seed robustness analysis for synthetic pipeline outputs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import PROJECT_ROOT
from src.pipeline import run_all

LOGGER = logging.getLogger("tekion.seed_validation")
OUTPUT_PATH = PROJECT_ROOT / "models" / "seed_robustness.json"

METRICS = (
    "rsf_ipcw_c_index",
    "rsf_ibs",
    "cox_ipcw_c_index",
    "cox_ibs",
    "oof_stall_flag_rate",
    "oof_stall_precision",
    "oof_stall_recall",
    "n_queue_fix",
    "n_queue_fix_and_review",
    "n_review",
    "queue_fix_false_comfort",
    "closability_recall",
    "selected_rsf_true_savings_ratio",
    "price_top_share_rsf",
    "price_top_share_true",
    "region_gap_days",
    "price_band_gap_days",
)


def _read_seed_metrics(seed: int) -> dict[str, float | int]:
    models = PROJECT_ROOT / "models"
    metrics = json.loads((models / "metrics.json").read_text(encoding="utf-8"))
    stall = json.loads(
        (models / "oof_stall_metrics.json").read_text(encoding="utf-8")
    )
    fix = json.loads((models / "fix_validation.json").read_text(encoding="utf-8"))
    explanation = json.loads(
        (models / "explanation_validation.json").read_text(encoding="utf-8")
    )
    network = json.loads(
        (PROJECT_ROOT / "data" / "console" / "network_gaps.json").read_text(
            encoding="utf-8"
        )
    )
    counts = fix["decision_counts"]
    truth = fix["true_validation"]
    return {
        "seed": seed,
        "rsf_ipcw_c_index": float(metrics["models"]["RSF"]["c_index_ipcw"]),
        "rsf_ibs": float(metrics["models"]["RSF"]["integrated_brier_score"]),
        "cox_ipcw_c_index": float(metrics["models"]["CoxPH"]["c_index_ipcw"]),
        "cox_ibs": float(metrics["models"]["CoxPH"]["integrated_brier_score"]),
        "oof_stall_flag_rate": float(stall["flag_rate"]),
        "oof_stall_precision": float(stall["precision"]),
        "oof_stall_recall": float(stall["recall"]),
        "n_queue_fix": float(counts["QUEUE_FIX"]),
        "n_queue_fix_and_review": float(counts["QUEUE_FIX_AND_REVIEW"]),
        "n_review": float(counts["FLAG_FOR_MANAGER_REVIEW"]),
        "queue_fix_false_comfort": float(truth["false_comfort_queue_fix_only"]),
        "closability_recall": float(truth["oracle_closability_recall"]),
        "selected_rsf_true_savings_ratio": float(
            truth["selected_savings"]["predicted_to_true_ratio_of_totals"]
        ),
        "price_top_share_rsf": float(explanation["price_top_share"]["rsf"]),
        "price_top_share_true": float(explanation["price_top_share"]["true"]),
        "region_gap_days": float(network["region_to_region"]["gap_days"]),
        "price_band_gap_days": float(network["price_band"]["gap_days"]),
    }


def _summary(
    rows: list[dict[str, float | int]],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        result[metric] = {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return result


def _decision_gate(summary: dict[str, dict[str, float]]) -> dict[str, Any]:
    false_comfort = summary["queue_fix_false_comfort"]
    queue_counts = summary["n_queue_fix"]
    queue_count_varies_over_2x = (
        queue_counts["min"] <= 0
        or queue_counts["max"] / queue_counts["min"] > 2.0
    )
    reasons = []
    if false_comfort["mean"] > 0.40:
        reasons.append("mean QUEUE_FIX false-comfort exceeds 40%")
    if false_comfort["sd"] > 0.08:
        reasons.append("QUEUE_FIX false-comfort SD exceeds 8 percentage points")
    if queue_count_varies_over_2x:
        reasons.append("QUEUE_FIX count varies by more than 2x across seeds")
    return {
        "stop_for_user_decision": bool(reasons),
        "reasons": reasons,
        "defaults_changed": False,
    }


def _write_report(
    rows: list[dict[str, float | int]],
    summary: dict[str, Any],
    gate: dict[str, Any],
) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "synthetic_data_only": True,
        "seed_results": rows,
        "summary_mean_sd_min_max": summary,
        "decision_gate": gate,
        "sd_definition": "sample standard deviation (ddof=1)",
    }
    OUTPUT_PATH.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Multi-seed synthetic robustness",
        "",
        "Five-seed results; each seed regenerates inventory and fold assignment. "
        "Values are synthetic and not real-world accuracy estimates.",
        "",
        "| Metric | Mean | SD | Min | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric, values in summary.items():
        lines.append(
            f"| {metric} | {values['mean']:.4f} | {values['sd']:.4f} "
            f"| {values['min']:.4f} | {values['max']:.4f} |"
        )
    lines.extend(["", f"Decision gate: **{'STOP' if gate['stop_for_user_decision'] else 'PASS'}**."])
    lines.extend(f"- {reason}" for reason in gate["reasons"])
    lines.append("- Defaults changed: no.")
    (PROJECT_ROOT / "docs" / "SEED_ROBUSTNESS.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def run_seed_validation(
    seeds: list[int],
    *,
    n: int = 6_000,
    skip_tune: bool = True,
) -> dict[str, Any]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two unique seeds.")
    results: list[dict[str, float | int]] = []
    for position, seed in enumerate(seeds, start=1):
        LOGGER.info("Seed %d/%d: %d", position, len(seeds), seed)
        run_all(seed=seed, n=n, skip_tune=skip_tune, fast=False)
        row = _read_seed_metrics(seed)
        results.append(row)
        LOGGER.info("Completed seed %d: %s", seed, row)
        _write_report(results, _summary(results), _decision_gate(_summary(results)))
    summary = _summary(results)
    gate = _decision_gate(summary)
    _write_report(results, summary, gate)
    print(json.dumps({"summary": summary, "decision_gate": gate}, indent=2))
    return {"seed_results": results, "summary": summary, "decision_gate": gate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--n", type=int, default=6_000)
    parser.add_argument("--skip-tune", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_seed_validation(args.seeds, n=args.n, skip_tune=args.skip_tune)


if __name__ == "__main__":
    main()
