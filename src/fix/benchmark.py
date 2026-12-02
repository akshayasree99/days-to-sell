"""Analysis-only synthetic price-cut benchmark; never used by the Fix engine."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import EFFORT_USD_PER_POINT, PROJECT_ROOT, T_NORMAL_DAYS
from src.common.true_model import true_median_days
from src.detect.crossfit import CROSSFIT_FEATURES_PATH, FOLDS_PATH, CrossFittedRSF
from src.fix.engine import (
    EXPLANATIONS_PATH,
    FIX_PLANS_PARQUET_PATH,
    FIX_PLANS_JSON_PATH,
    INVENTORY_PATH,
)
from src.fix.narrative import render_fix_narrative

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "fix_benchmark.json"
PLAN_LABEL = "informational for the manager, not a recommendation"
PRICE_POSITION_STEP = 0.01


def _grid(current: float, lower_bound: float) -> list[float]:
    if current <= lower_bound:
        return [float(current)]
    count = int(math.floor((current - lower_bound) / PRICE_POSITION_STEP))
    values = [
        float(current - index * PRICE_POSITION_STEP)
        for index in range(count + 1)
    ]
    if values[-1] > lower_bound + 1e-10:
        values.append(float(lower_bound))
    else:
        values[-1] = float(lower_bound)
    return values


def _true_positions(frame: pd.DataFrame, truth: dict[str, Any]) -> pd.Series:
    fair_by_vin = truth["fair_price_model"]["price_fair_true_by_vin"]
    fair = frame["vin_id"].astype(str).map(fair_by_vin)
    if fair.isna().any():
        raise ValueError("Ground truth is missing one or more fair prices.")
    return (frame["price_ask"].astype(float) - fair.astype(float)) / fair.astype(float)


def _first_closing(
    values: pd.DataFrame,
    *,
    target: float,
) -> pd.Series | None:
    closing = values.loc[values["T_hat"].astype(float) <= target]
    if closing.empty:
        return None
    return closing.sort_values(
        ["price_cut_delta_position", "price_position"],
        ascending=[True, False],
        kind="stable",
    ).iloc[0]


def run_price_benchmark(
    *,
    inventory_path: Path = INVENTORY_PATH,
    feature_predictions_path: Path = CROSSFIT_FEATURES_PATH,
    plans_path: Path = FIX_PLANS_JSON_PATH,
    truth_path: Path = TRUTH_PATH,
    output_path: Path = OUTPUT_PATH,
    folds_path: Path = FOLDS_PATH,
) -> dict[str, Any]:
    """Find price-only target crossings under RSF and truth for context only."""
    inventory = pd.read_parquet(inventory_path)
    features = pd.read_parquet(feature_predictions_path)
    explanations = pd.read_parquet(EXPLANATIONS_PATH)[
        ["vin_id", "peers_json"]
    ]
    prepared = inventory.merge(
        features,
        on="vin_id",
        how="left",
        validate="one_to_one",
    ).merge(
        explanations,
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    model = CrossFittedRSF.load(folds_path=folds_path)
    fair_by_vin = truth["fair_price_model"]["price_fair_true_by_vin"]
    prepared["price_position_true"] = _true_positions(prepared, truth).to_numpy()
    prepared_by_vin = prepared.set_index(prepared["vin_id"].astype(str), drop=False)
    true_median_values = true_median_days(
        prepared,
        truth,
        true_price_positions=prepared["price_position_true"].to_numpy(dtype=float),
    )
    true_median_by_vin = pd.Series(
        true_median_values.to_numpy(dtype=float),
        index=prepared["vin_id"].astype(str),
    )
    sold = prepared["sold"].astype(bool)
    rsf_floor = float(prepared.loc[sold, "price_position"].quantile(0.05))
    true_floor = float(prepared.loc[sold, "price_position_true"].quantile(0.05))

    def true_peer_target(vin: str, plan: dict[str, Any]) -> float:
        if plan.get("target_mode") == "fixed_t_normal":
            return float(plan["T_target"])
        peer_records = json.loads(str(prepared_by_vin.loc[vin, "peers_json"]))
        if len(peer_records) != 5:
            raise ValueError(f"Expected five saved peer VINs for {vin}.")
        peer_values = [true_median_by_vin.loc[str(peer["vin_id"])] for peer in peer_records]
        return min(float(T_NORMAL_DAYS), float(np.mean(peer_values)))

    rsf_candidate_rows: list[dict[str, Any]] = []
    true_candidate_rows: list[dict[str, Any]] = []
    for plan in plans:
        vin = str(plan["vin_id"])
        car = prepared_by_vin.loc[vin]
        target = float(plan["T_target"])
        method = "rmst" if plan.get("used_rmst", False) else "median"
        for value in _grid(float(car["price_position"]), rsf_floor):
            candidate = car.to_dict()
            candidate["price_position"] = value
            candidate["price_cut_delta_position"] = max(
                0.0, float(car["price_position"]) - value
            )
            candidate["target"] = target
            candidate["method"] = method
            rsf_candidate_rows.append(candidate)
        for value in _grid(float(car["price_position_true"]), true_floor):
            candidate = car.to_dict()
            candidate["price_position_true_candidate"] = value
            candidate["price_cut_delta_position"] = max(
                0.0, float(car["price_position_true"]) - value
            )
            candidate["target"] = true_peer_target(vin, plan)
            true_candidate_rows.append(candidate)

    rsf_predictions = pd.DataFrame(rsf_candidate_rows)
    for method in ("median", "rmst"):
        method_mask = rsf_predictions["method"] == method
        method_rows = rsf_predictions.loc[method_mask]
        if method_rows.empty:
            continue
        for fold in sorted(method_rows["fold"].astype(int).unique()):
            fold_mask = method_mask & (rsf_predictions["fold"].astype(int) == fold)
            rows = rsf_predictions.loc[fold_mask]
            prediction = model.predict_with_fold(
                rows,
                fold,
                estimator="rsf",
                method=method,  # type: ignore[arg-type]
            )
            rsf_predictions.loc[fold_mask, "T_hat"] = prediction[
                "T_hat"
            ].to_numpy(dtype=float)

    true_predictions = pd.DataFrame(true_candidate_rows)
    if not true_predictions.empty:
        true_predictions["T_hat"] = true_median_days(
            true_predictions,
            truth,
            true_price_positions=true_predictions[
                "price_position_true_candidate"
            ].to_numpy(dtype=float),
        ).to_numpy(dtype=float)

    rsf_results: dict[str, dict[str, Any]] = {}
    true_results: dict[str, dict[str, Any]] = {}
    for plan in plans:
        vin = str(plan["vin_id"])
        car = prepared_by_vin.loc[vin]
        rsf_row = _first_closing(
            rsf_predictions.loc[rsf_predictions["vin_id"].astype(str) == vin],
            target=float(plan["T_target"]),
        )
        true_row = _first_closing(
            true_predictions.loc[true_predictions["vin_id"].astype(str) == vin],
            target=float(true_peer_target(vin, plan)),
        )

        def summarize(row: pd.Series | None, *, is_true: bool) -> dict[str, Any]:
            if row is None:
                return {
                    "closes_target": False,
                    "price_cut_delta_position": None,
                    "discount_dollars": None,
                    "percent_of_ask": None,
                }
            fair = (
                float(fair_by_vin[vin])
                if is_true
                else float(car["price_fair_hat"])
            )
            delta_position = float(row["price_cut_delta_position"])
            dollars = delta_position * fair
            return {
                "closes_target": True,
                "price_cut_delta_position": delta_position,
                "discount_dollars": dollars,
                "percent_of_ask": dollars / float(car["price_ask"]) * 100.0,
            }

        rsf_results[vin] = summarize(rsf_row, is_true=False)
        true_results[vin] = summarize(true_row, is_true=True)

    queue_plans = [plan for plan in plans if plan["decision"] == "QUEUE_FIX"]
    queue_discount = [
        rsf_results[str(plan["vin_id"])]["discount_dollars"]
        for plan in queue_plans
        if rsf_results[str(plan["vin_id"])]["discount_dollars"] is not None
    ]
    queue_true_discount = [
        true_results[str(plan["vin_id"])]["discount_dollars"]
        for plan in queue_plans
        if true_results[str(plan["vin_id"])]["discount_dollars"] is not None
    ]
    queue_comparisons: list[dict[str, Any]] = []
    for plan in queue_plans:
        vin = str(plan["vin_id"])
        discount = rsf_results[vin]["discount_dollars"]
        effort = float(plan["effort"])
        fix_cost = effort * float(EFFORT_USD_PER_POINT)
        break_even = (
            float(discount) / effort
            if discount is not None and effort > 0
            else None
        )
        comparison = {
            "fix_cost_usd_assumption": fix_cost,
            "effort_usd_per_point_assumption": float(EFFORT_USD_PER_POINT),
            "discount_cost_usd": discount,
            "fix_cheaper_than_discount": (
                bool(fix_cost < float(discount))
                if discount is not None
                else None
            ),
            "break_even_usd_per_effort_point": break_even,
        }
        plan["effort_discount_comparison"] = comparison
        queue_comparisons.append(comparison)
    review_plans = [
        plan
        for plan in plans
        if plan["decision"] == "FLAG_FOR_MANAGER_REVIEW"
    ]
    review_with_only_price_cut = [
        plan
        for plan in review_plans
        if not plan.get("has_nonprice_closing_candidate", False)
        and rsf_results[str(plan["vin_id"])]["closes_target"]
    ]
    for plan in plans:
        vin = str(plan["vin_id"])
        rsf = rsf_results[vin]
        true = true_results[vin]
        plan["price_cut_benchmark"] = {
            "rsf": rsf,
            "true": true,
            "label": PLAN_LABEL,
            "synthetic_data_only": True,
        }
        if plan["decision"] in {
            "QUEUE_FIX_AND_REVIEW",
            "FLAG_FOR_MANAGER_REVIEW",
        }:
            plan["price_cut_equivalent_pct"] = rsf["percent_of_ask"]
            plan["price_cut_label"] = PLAN_LABEL
        else:
            plan["price_cut_equivalent_pct"] = rsf["percent_of_ask"]
            plan["price_cut_label"] = PLAN_LABEL
        plan["narrative"] = render_fix_narrative(plan)

    break_even_values = [
        float(item["break_even_usd_per_effort_point"])
        for item in queue_comparisons
        if item["break_even_usd_per_effort_point"] is not None
    ]
    comparable_fix_costs = [
        item
        for item in queue_comparisons
        if item["fix_cheaper_than_discount"] is not None
    ]

    summary = {
        "synthetic_data_only": True,
        "label": PLAN_LABEL,
        "price_position_step": PRICE_POSITION_STEP,
        "sold_price_position_5th_percentile": {
            "crossfit_fair_value": rsf_floor,
            "true_fair_value_validation_only": true_floor,
        },
        "queue_fix_discount_cost": {
            "estimand": (
                "Asking-price reduction in USD; interpreted as dollar-for-dollar "
                "gross margin foregone, assuming unit cost is unchanged."
            ),
            "n_queue_plans_with_rsf_closing_cut": len(queue_discount),
            "n_queue_plans_with_true_closing_cut": len(queue_true_discount),
            "rsf_mean_discount_dollars": (
                float(np.mean(queue_discount)) if queue_discount else None
            ),
            "rsf_median_discount_dollars": (
                float(np.median(queue_discount)) if queue_discount else None
            ),
            "true_mean_discount_dollars": (
                float(np.mean(queue_true_discount)) if queue_true_discount else None
            ),
            "true_median_discount_dollars": (
                float(np.median(queue_true_discount)) if queue_true_discount else None
            ),
            "mean_nonprice_effort_points": (
                float(np.mean([plan["effort"] for plan in queue_plans]))
                if queue_plans
                else None
            ),
            "effort_usd_per_point_assumption": float(EFFORT_USD_PER_POINT),
            "assumption_label": (
                "ASSUMPTION: the dealership must supply the actual cost per effort point."
            ),
            "mean_fix_cost_usd": (
                float(np.mean([item["fix_cost_usd_assumption"] for item in queue_comparisons]))
                if queue_comparisons
                else None
            ),
            "n_queue_plans_comparable": len(comparable_fix_costs),
            "share_fix_cheaper_than_discount": (
                float(
                    np.mean(
                        [
                            item["fix_cheaper_than_discount"]
                            for item in comparable_fix_costs
                        ]
                    )
                )
                if comparable_fix_costs
                else None
            ),
            "break_even_usd_per_effort_point_mean": (
                float(np.mean(break_even_values)) if break_even_values else None
            ),
            "break_even_usd_per_effort_point_median": (
                float(np.median(break_even_values)) if break_even_values else None
            ),
        },
        "review_price_cut_only_option": {
            "review_count": len(review_plans),
            "with_no_enumerated_nonprice_closing_action_but_rsf_price_cut_closes": len(
                review_with_only_price_cut
            ),
            "share": (
                len(review_with_only_price_cut) / len(review_plans)
                if review_plans
                else None
            ),
        },
        "per_vin": {
            vin: {"rsf": rsf_results[vin], "true": true_results[vin]}
            for vin in rsf_results
        },
        "note": (
            "Price cuts are analysis-only synthetic equivalents, not recommended "
            "actions. True-model values are for post-hoc validation."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plans_path.write_text(
        json.dumps(plans, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if FIX_PLANS_PARQUET_PATH.is_file():
        plan_frame = pd.read_parquet(FIX_PLANS_PARQUET_PATH)
        narrative_by_vin = {
            str(plan["vin_id"]): plan["narrative"] for plan in plans
        }
        plan_frame["narrative"] = plan_frame["vin_id"].astype(str).map(
            narrative_by_vin
        )
        update_by_vin = {str(plan["vin_id"]): plan for plan in plans}
        for column in (
            "price_cut_equivalent_pct",
            "price_cut_label",
            "price_cut_benchmark",
            "effort_discount_comparison",
        ):
            if any(column in plan for plan in plans):
                plan_frame[column] = plan_frame["vin_id"].astype(str).map(
                    lambda vin: update_by_vin.get(str(vin), {}).get(column)
                )
        plan_frame.to_parquet(FIX_PLANS_PARQUET_PATH, index=False)
    print(json.dumps({key: value for key, value in summary.items() if key != "per_vin"}, indent=2))
    print(f"Saved synthetic analysis: {output_path}; updated {plans_path}")
    return summary


def main() -> None:
    run_price_benchmark()


if __name__ == "__main__":
    main()
