"""Aggregate-only console health and synthetic network summaries."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    EFFORT_USD_PER_POINT,
    GAP_TOLERANCE_DAYS,
    PROJECT_ROOT,
    REQUIRE_COX_AGREEMENT,
    SAFETY_MARGIN_DAYS,
    STALL_SURVIVAL_THRESHOLD,
    T_NORMAL_DAYS,
)


def sha256_file(path: Path) -> str:
    """Hash a file incrementally to avoid loading model artifacts into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_network_gaps(
    inventory_path: Path,
    crossfit_features_path: Path,
) -> dict[str, Any]:
    """Compatibility wrapper around the dealer-aware network-gap module."""
    from src.console.network_gaps import build_network_gaps as build

    return build(inventory_path, crossfit_features_path)


def build_model_health(
    *,
    metrics_path: Path,
    oof_stall_metrics_path: Path,
    fix_summary_path: Path,
    fix_validation_path: Path,
    benchmark_path: Path,
    explanations_path: Path,
    fix_plans_path: Path,
    input_hashes: dict[str, str],
) -> dict[str, Any]:
    """Create health metrics without any per-unit truth or validation rows."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    stall = json.loads(oof_stall_metrics_path.read_text(encoding="utf-8"))
    fix_summary = json.loads(fix_summary_path.read_text(encoding="utf-8"))
    validation = json.loads(fix_validation_path.read_text(encoding="utf-8"))
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    explanations = pd.read_parquet(explanations_path)
    fix_plans = pd.read_parquet(fix_plans_path)
    models = metrics["models"]
    model_metrics = {
        label: {
            "ipcw_c_index": float(models[key]["c_index_ipcw"]),
            "integrated_brier_score": float(models[key]["integrated_brier_score"]),
            "auc_at_30_60_90": {
                str(day): float(models[key][f"auc_{day}"])
                for day in (30, 60, 90)
            },
        }
        for label, key in (
            ("RSF", "RSF"),
            ("Cox", "CoxPH"),
            ("Kaplan-Meier", "Kaplan-Meier"),
        )
    }
    fix_validation = validation["true_validation"]
    bucket_values = explanations[
        ["phi_photo", "phi_listing", "phi_price", "phi_other"]
    ].astype(float)
    absolute = bucket_values.abs().sum()
    absolute_total = float(absolute.sum())
    bucket_mix = {
        column.removeprefix("phi_"): (
            float(value / absolute_total) if absolute_total else 0.0
        )
        for column, value in absolute.items()
    }
    economics = benchmark["queue_fix_discount_cost"]
    fix_mean_effort = float(
        fix_summary["mean_effort_by_decision"].get("QUEUE_FIX") or 0.0
    )
    comparable_plans = fix_plans.loc[
        (fix_plans["decision"] == "QUEUE_FIX")
        & fix_plans["price_cut_equivalent_pct"].notna()
    ]
    comparable_mean_effort = (
        float(comparable_plans["effort"].astype(float).mean())
        if not comparable_plans.empty
        else 0.0
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_label": "Synthetic demonstration data; model estimates, not guarantees.",
        "validation_split": "held-out test split for survival metrics",
        "survival_metrics": model_metrics,
        "oof_stall": {
            "n_unsold": int(stall["n_unsold"]),
            "n_flagged": int(stall["n_flagged"]),
            "flag_rate": float(stall["flag_rate"]),
            "threshold": float(stall["threshold"]),
            "precision": float(stall["precision"]),
            "recall": float(stall["recall"]),
            "f1": float(stall["f1"]),
            "label_scope": "aggregate synthetic-truth evaluation only",
        },
        "fix": {
            "decision_counts": fix_summary["decision_counts"],
            "reason_counts": fix_summary["reason_counts"],
            "false_comfort_queue_fix_only": float(
                fix_validation["false_comfort_queue_fix_only"]
            ),
            "false_comfort_all_queued": float(
                fix_validation["false_comfort_queue_and_queue_review"]
            ),
            "oracle_closability_recall": float(
                fix_validation["oracle_closability_recall"]
            ),
            "selected_rsf_to_true_savings_ratio": float(
                fix_validation["selected_savings"][
                    "predicted_to_true_ratio_of_totals"
                ]
            ),
            "candidate_savings_mae_days": float(
                fix_validation["all_candidate_savings"][
                    "rsf_true_savings_mae_days"
                ]
            ),
            "mean_peer_agreement": float(explanations["peer_agreement"].mean()),
            "peer_consistency_counts": {
                str(key): int(value)
                for key, value in explanations["peer_consistency"]
                .value_counts()
                .items()
            },
            "high_confidence_explanations": int(
                (explanations["peer_consistency"] == "high").sum()
            ),
            "max_group_additivity_error": float(
                explanations["additivity_max_abs_error"].max()
            ),
            "bucket_mix_absolute_share": bucket_mix,
        },
        "economics_assumption": {
            "effort_usd_per_point": float(EFFORT_USD_PER_POINT),
            "is_assumption": True,
            "comparison_is_informational": True,
            "mean_queued_effort_points": fix_mean_effort,
            "mean_comparable_effort_points": comparable_mean_effort,
            "mean_fix_cost_usd_at_default": float(
                comparable_mean_effort * EFFORT_USD_PER_POINT
            ),
            "mean_discount_cost_usd": float(
                economics["rsf_mean_discount_dollars"]
            ),
            "n_queue_plans_with_discount_comparison": int(
                economics["n_queue_plans_comparable"]
            ),
            "share_fix_cheaper_than_discount_at_default": float(
                economics["share_fix_cheaper_than_discount"]
            ),
            "break_even_usd_per_effort_point_mean": float(
                economics["break_even_usd_per_effort_point_mean"]
            ),
            "break_even_usd_per_effort_point_median": float(
                economics["break_even_usd_per_effort_point_median"]
            ),
        },
        "thresholds": {
            "T_NORMAL_DAYS": float(T_NORMAL_DAYS),
            "stall_survival_threshold": float(STALL_SURVIVAL_THRESHOLD),
            "gap_tolerance_days": float(GAP_TOLERANCE_DAYS),
            "safety_margin_days": float(SAFETY_MARGIN_DAYS),
            "require_cox_agreement": bool(REQUIRE_COX_AGREEMENT),
            "low_effort_max": float(fix_summary["low_effort_max"]),
        },
        "figures": {
            "calibration": "docs/figures/calibration.png",
            "survival_examples": "docs/figures/survival_examples.png",
            "attribution_validation": "docs/figures/attribution_validation.png",
            "bucket_mix": "docs/figures/bucket_mix.png",
        },
        "assumption_flags": {
            "synthetic_data_only": True,
            "per_unit_truth_used": False,
            "real_world_outcomes_validated": False,
            "effort_to_dollar_conversion_assumed": True,
            "price_cut_comparison_is_recommendation": False,
        },
        "input_sha256": input_hashes,
    }
