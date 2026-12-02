"""Enumerative, cross-fitted non-price fix planning for OOF-stalled vehicles."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    GAP_TOLERANCE_DAYS,
    LOW_EFFORT_MAX,
    MIN_DAYS_SAVED,
    PHOTO_QUALITY_INCREASE_STEPS,
    PROJECT_ROOT,
    REQUIRE_COX_AGREEMENT,
    SAFETY_MARGIN_DAYS,
    TARGET_MODE,
    T_NORMAL_DAYS,
    EFFORT_COST_PER_UNIT,
)
from src.detect.crossfit import (
    CROSSFIT_FEATURES_PATH,
    FOLDS_PATH,
    CrossFittedRSF,
)
from src.fix.actions import ActionSpace
from src.fix.narrative import render_fix_narrative

INVENTORY_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
STALL_FLAGS_PATH = PROJECT_ROOT / "data" / "processed" / "stall_flags_oof.parquet"
EXPLANATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "explanations.parquet"
FIX_PLANS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "fix_plans.parquet"
FIX_PLANS_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "fix_plans.json"
FIX_SUMMARY_PATH = PROJECT_ROOT / "models" / "fix_summary.json"
MAX_PROJECTED_SECONDS = 15 * 60
DECISIONS = (
    "QUEUE_FIX",
    "QUEUE_FIX_AND_REVIEW",
    "FLAG_FOR_MANAGER_REVIEW",
)
TARGET_MODES = ("peer_parity", "fixed_t_normal")


def _ordered_candidates(
    candidates: pd.DataFrame,
    *,
    sort_by_effort: bool,
) -> pd.DataFrame:
    """Apply deterministic objective and tie-breaking rules."""
    frame = candidates.copy()
    if sort_by_effort:
        return frame.sort_values(
            ["effort", "days_saved", "edited_feature_count", "candidate_id"],
            ascending=[True, False, True, True],
            kind="stable",
        )
    return frame.sort_values(
        ["days_saved", "effort", "edited_feature_count", "candidate_id"],
        ascending=[False, True, True, True],
        kind="stable",
    )


def choose_fix_plan(
    candidates: pd.DataFrame,
    *,
    target: float = T_NORMAL_DAYS,
    budget: float = LOW_EFFORT_MAX,
    min_days_saved: float = MIN_DAYS_SAVED,
    gap_tolerance: float = GAP_TOLERANCE_DAYS,
    safety_margin: float = SAFETY_MARGIN_DAYS,
    require_cox_agreement: bool = REQUIRE_COX_AGREEMENT,
    top_bucket: str | None = None,
) -> dict[str, Any]:
    """Choose a safe closure, model-disagreement review, or best partial action."""
    required = {
        "candidate_id", "T_hat", "T_hat_cox", "effort",
        "edited_feature_count", "edits",
    }
    missing = sorted(required - set(candidates.columns))
    if missing or candidates.empty:
        raise ValueError(f"Candidate predictions missing columns or rows: {missing}")
    frame = candidates.copy()
    baseline_rows = frame.loc[frame["effort"].astype(float) == 0]
    if baseline_rows.empty:
        raise ValueError("Candidate predictions must include the effort-zero action.")
    baseline = float(baseline_rows.sort_values("candidate_id").iloc[0]["T_hat"])
    baseline_cox = float(
        baseline_rows.sort_values("candidate_id").iloc[0]["T_hat_cox"]
    )
    frame["T_hat_before"] = baseline
    frame["T_hat_cox_before"] = baseline_cox
    frame["days_saved"] = baseline - frame["T_hat"].astype(float)
    frame["cox_days_saved"] = baseline_cox - frame["T_hat_cox"].astype(float)

    gap = baseline - float(target)
    if gap <= gap_tolerance:
        selected = baseline_rows.sort_values("candidate_id").iloc[0]
        return {
            "candidate": selected,
            "decision": "FLAG_FOR_MANAGER_REVIEW",
            "reason": "NO_MODEL_GAP",
            "T_hat_before": baseline,
            "T_hat_cox_before": baseline_cox,
            "gap": gap,
            "days_saved": 0.0,
            "closing_candidate_exists": True,
        }

    close_limit = float(target) - float(safety_margin)
    rsf_closing = frame.loc[frame["T_hat"].astype(float) <= close_limit]
    cox_closing = frame.loc[frame["T_hat_cox"].astype(float) <= close_limit]
    both_closing = frame.loc[
        (frame["T_hat"].astype(float) <= close_limit)
        & (frame["T_hat_cox"].astype(float) <= close_limit)
    ]
    affordable = frame.loc[frame["effort"].astype(float) <= budget + 1e-12]
    partial_ordered = _ordered_candidates(affordable, sort_by_effort=False)
    best_partial = partial_ordered.iloc[0]

    eligible_closures = (
        both_closing if require_cox_agreement else rsf_closing
    )
    qualifying_closures = eligible_closures.loc[
        (eligible_closures["effort"].astype(float) <= budget + 1e-12)
        & (eligible_closures["days_saved"].astype(float) >= min_days_saved)
    ]
    qualifying_closures = _ordered_candidates(
        qualifying_closures,
        sort_by_effort=True,
    )
    if not qualifying_closures.empty:
        return {
            "candidate": qualifying_closures.iloc[0],
            "decision": "QUEUE_FIX",
            "reason": "CLOSING_FIX_WITHIN_BUDGET",
            "T_hat_before": baseline,
            "T_hat_cox_before": baseline_cox,
            "gap": gap,
            "days_saved": float(qualifying_closures.iloc[0]["days_saved"]),
            "closing_candidate_exists": not both_closing.empty,
        }

    rsf_only = rsf_closing.loc[
        (rsf_closing["T_hat_cox"].astype(float) > close_limit)
        & (rsf_closing["effort"].astype(float) <= budget + 1e-12)
        & (rsf_closing["days_saved"].astype(float) >= min_days_saved)
    ]
    rsf_only = _ordered_candidates(rsf_only, sort_by_effort=True)
    if require_cox_agreement and not rsf_only.empty:
        return {
            "candidate": rsf_only.iloc[0],
            "decision": "QUEUE_FIX_AND_REVIEW",
            "reason": "MODELS_DISAGREE",
            "T_hat_before": baseline,
            "T_hat_cox_before": baseline_cox,
            "gap": gap,
            "days_saved": float(rsf_only.iloc[0]["days_saved"]),
            "closing_candidate_exists": not both_closing.empty,
        }

    if (
        float(best_partial["days_saved"]) >= min_days_saved
        and float(best_partial["T_hat"]) > close_limit
    ):
        return {
            "candidate": best_partial,
            "decision": "QUEUE_FIX_AND_REVIEW",
            "reason": "PARTIAL_FIX",
            "T_hat_before": baseline,
            "T_hat_cox_before": baseline_cox,
            "gap": gap,
            "days_saved": float(best_partial["days_saved"]),
            "closing_candidate_exists": not both_closing.empty,
        }

    affordable_rsf_closing = rsf_closing.loc[
        rsf_closing["effort"].astype(float) <= budget + 1e-12
    ]
    affordable_both_closing = both_closing.loc[
        both_closing["effort"].astype(float) <= budget + 1e-12
    ]
    if (
        top_bucket == "price"
        and (
            both_closing.empty
            if require_cox_agreement
            else rsf_closing.empty
        )
    ):
        reason = "PRICE_LED_NO_NONPRICE_CLOSE"
    elif rsf_closing.empty:
        reason = (
            "SAVINGS_BELOW_MIN"
            if float(best_partial["days_saved"]) > 0
            else "NO_FEASIBLE_NON_PRICE_FIX"
        )
    elif affordable_rsf_closing.empty:
        reason = "EFFORT_ABOVE_BUDGET"
    else:
        reason = "SAVINGS_BELOW_MIN"
    return {
        "candidate": best_partial,
        "decision": "FLAG_FOR_MANAGER_REVIEW",
        "reason": reason,
        "T_hat_before": baseline,
        "T_hat_cox_before": baseline_cox,
        "gap": gap,
        "days_saved": float(best_partial["days_saved"]),
        "closing_candidate_exists": not both_closing.empty,
    }


def target_for_car(
    car: pd.Series | dict[str, Any],
    target_mode: str = TARGET_MODE,
) -> float:
    """Get fixed or capped peer-parity target from the car's five peer records."""
    if target_mode == "fixed_t_normal":
        return float(T_NORMAL_DAYS)
    if target_mode != "peer_parity":
        raise ValueError(f"Unsupported target mode: {target_mode}")
    values = car if isinstance(car, pd.Series) else pd.Series(car)
    peers = json.loads(str(values["peers_json"]))
    if len(peers) != 5:
        raise ValueError(
            f"Peer-parity target needs five reference cars for VIN {values['vin_id']}."
        )
    peer_medians = [float(peer["T_hat_ref"]) for peer in peers]
    if not np.isfinite(peer_medians).all():
        raise ValueError(f"Peer reference predictions are invalid for VIN {values['vin_id']}.")
    return min(float(T_NORMAL_DAYS), float(np.mean(peer_medians)))


def _prepare_inputs(
    inventory_path: Path,
    flags_path: Path,
    feature_predictions_path: Path,
    explanations_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    inventory = pd.read_parquet(inventory_path)
    features = pd.read_parquet(feature_predictions_path)
    flags = pd.read_parquet(flags_path)
    explanations = pd.read_parquet(explanations_path)
    prepared = inventory.merge(
        features,
        on="vin_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_crossfit"),
    )
    if prepared[["fold", "price_fair_hat", "price_position"]].isna().any().any():
        raise ValueError("Cross-fitted feature predictions are incomplete.")
    flag_rows = flags.loc[flags["stalled"].astype(bool), ["vin_id", "stalled"]]
    explanation_columns = ["vin_id", "top_bucket", "T_hat_ref", "peers_json"]
    joined = (
        prepared.merge(flag_rows, on="vin_id", how="inner", validate="one_to_one")
        .merge(
            explanations[explanation_columns],
            on="vin_id",
            how="left",
            validate="one_to_one",
        )
    )
    if joined.empty:
        raise ValueError("No official OOF-stalled vehicles are available.")
    if joined["sold"].astype(bool).any():
        raise ValueError("The official OOF stall list unexpectedly includes sold VINs.")
    if joined[["top_bucket", "T_hat_ref", "peers_json"]].isna().any().any():
        raise ValueError("An OOF-stalled vehicle is missing its explanation/peer target.")
    joined["peer_target_uncapped"] = joined["peers_json"].map(
        lambda value: float(
            np.mean([float(peer["T_hat_ref"]) for peer in json.loads(str(value))])
        )
    )
    joined["peer_target"] = joined["peer_target_uncapped"].clip(
        upper=float(T_NORMAL_DAYS)
    )
    return prepared, joined.sort_values("vin_id", kind="stable").reset_index(drop=True)


def _make_candidate_map(
    stalled: pd.DataFrame,
    action_space: ActionSpace,
) -> dict[str, pd.DataFrame]:
    by_vin: dict[str, pd.DataFrame] = {}
    for _, car in stalled.iterrows():
        vin = str(car["vin_id"])
        frame = action_space.enumerate(car)
        frame["vin_id"] = vin
        frame["fold"] = int(car["fold"])
        frame["candidate_id"] = np.arange(len(frame), dtype=np.int64)
        by_vin[vin] = frame
    return by_vin


def _concat_candidates(candidate_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(candidate_map.values(), ignore_index=True, sort=False)


def _score_candidates(
    crossfit: CrossFittedRSF,
    candidates: pd.DataFrame,
    *,
    estimator: str = "rsf",
    method: str = "median",
) -> tuple[pd.DataFrame, float]:
    """Batch-scoring candidate rows per held-out fold; return rows and runtime."""
    result = candidates.copy()
    result["T_hat"] = np.nan
    result["capped"] = False
    started = time.perf_counter()
    for fold in sorted(result["fold"].astype(int).unique()):
        mask = result["fold"].astype(int) == fold
        rows = result.loc[mask]
        prediction = crossfit.predict_with_fold(
            rows,
            fold,
            estimator=estimator,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
        )
        result.loc[mask, "T_hat"] = prediction["T_hat"].to_numpy(dtype=float)
        result.loc[mask, "capped"] = prediction["capped"].to_numpy(dtype=bool)
    elapsed = time.perf_counter() - started
    if result["T_hat"].isna().any() or not np.isfinite(result["T_hat"]).all():
        raise RuntimeError("Cross-fitted candidate predictions are incomplete.")
    return result, elapsed


def _score_five_car_sample(
    crossfit: CrossFittedRSF,
    candidate_map: dict[str, pd.DataFrame],
) -> tuple[int, float]:
    sample = _concat_candidates(
        dict(list(sorted(candidate_map.items()))[: min(5, len(candidate_map))])
    )
    _, rsf_elapsed = _score_candidates(crossfit, sample, estimator="rsf")
    _, cox_elapsed = _score_candidates(crossfit, sample, estimator="cox")
    return len(sample), rsf_elapsed + cox_elapsed


def _score_both_models(
    crossfit: CrossFittedRSF,
    candidates: pd.DataFrame,
    *,
    method: str = "median",
) -> tuple[pd.DataFrame, float]:
    """Score the same candidate rows with cross-fitted RSF and Cox estimators."""
    prediction_columns = {"T_hat", "capped", "T_hat_cox", "capped_cox"}
    candidates = candidates.drop(
        columns=[column for column in prediction_columns if column in candidates],
    )
    rsf, rsf_elapsed = _score_candidates(
        crossfit, candidates, estimator="rsf", method=method
    )
    cox, cox_elapsed = _score_candidates(
        crossfit, candidates, estimator="cox", method=method
    )
    cox_columns = cox[
        ["vin_id", "candidate_id", "T_hat", "capped"]
    ].rename(
        columns={
            "T_hat": "T_hat_cox",
            "capped": "capped_cox",
        }
    )
    result = rsf.rename(
        columns={"T_hat": "T_hat", "capped": "capped_rsf"}
    ).merge(
        cox_columns,
        on=["vin_id", "candidate_id"],
        how="left",
        validate="one_to_one",
    )
    if result["T_hat_cox"].isna().any() or not np.isfinite(
        result["T_hat_cox"].astype(float)
    ).all():
        raise RuntimeError("Cross-fitted Cox candidate predictions are incomplete.")
    return result, rsf_elapsed + cox_elapsed


def _sensitivity_table(
    predictions_by_vin: dict[str, pd.DataFrame],
    stalled_by_vin: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for target_name in TARGET_MODES:
        for budget in (4.0, 6.0, 8.0):
            for gap_tolerance in (0.0, 2.0, 5.0):
                counts = {decision: 0 for decision in DECISIONS}
                reasons: dict[str, int] = {}
                metrics: dict[str, list[dict[str, float]]] = {
                    decision: [] for decision in DECISIONS
                }
                for vin, candidates in predictions_by_vin.items():
                    target = target_for_car(
                        stalled_by_vin.loc[vin], target_name
                    )
                    result = choose_fix_plan(
                        candidates,
                        target=target,
                        budget=budget,
                        gap_tolerance=gap_tolerance,
                    )
                    counts[result["decision"]] += 1
                    reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
                    selected = result["candidate"]
                    metrics[result["decision"]].append(
                        {
                            "effort": float(selected["effort"]),
                            "days_saved_rsf": float(result["days_saved"]),
                            "days_saved_cox": float(
                                result["T_hat_cox_before"]
                                - float(selected["T_hat_cox"])
                            ),
                        }
                    )
                rows.append(
                    {
                        "target_mode": target_name,
                        "budget": budget,
                        "gap_tolerance_days": gap_tolerance,
                        **counts,
                        "reason_counts": reasons,
                        "mean_by_decision": {
                            decision: {
                                "n": len(metrics[decision]),
                                "mean_effort": (
                                    float(np.mean([item["effort"] for item in metrics[decision]]))
                                    if metrics[decision]
                                    else None
                                ),
                                "mean_days_saved_rsf": (
                                    float(np.mean([item["days_saved_rsf"] for item in metrics[decision]]))
                                    if metrics[decision]
                                    else None
                                ),
                                "mean_days_saved_cox": (
                                    float(np.mean([item["days_saved_cox"] for item in metrics[decision]]))
                                    if metrics[decision]
                                    else None
                                ),
                            }
                            for decision in DECISIONS
                        },
                    }
                )
    return rows


def run_fix(
    *,
    inventory_path: Path = INVENTORY_PATH,
    flags_path: Path = STALL_FLAGS_PATH,
    feature_predictions_path: Path = CROSSFIT_FEATURES_PATH,
    explanations_path: Path = EXPLANATIONS_PATH,
    folds_path: Path = FOLDS_PATH,
    output_parquet: Path = FIX_PLANS_PARQUET_PATH,
    output_json: Path = FIX_PLANS_JSON_PATH,
    summary_path: Path = FIX_SUMMARY_PATH,
) -> dict[str, Any]:
    """Plan actions for all OOF stalls, benchmark grid runtime, and save plans."""
    started = time.perf_counter()
    prepared, stalled = _prepare_inputs(
        inventory_path, flags_path, feature_predictions_path, explanations_path
    )
    crossfit = CrossFittedRSF.load(folds_path=folds_path)
    default_space = ActionSpace(prepared)
    candidate_map = _make_candidate_map(stalled, default_space)
    total_candidates = sum(len(frame) for frame in candidate_map.values())

    benchmark_rows, benchmark_seconds = _score_five_car_sample(
        crossfit, candidate_map
    )
    projected_seconds = (
        benchmark_seconds * total_candidates / benchmark_rows
        if benchmark_rows
        else 0.0
    )
    selected_quality_steps = list(PHOTO_QUALITY_INCREASE_STEPS)
    coarse_grid_used = False
    if projected_seconds > MAX_PROJECTED_SECONDS:
        selected_quality_steps = [max(PHOTO_QUALITY_INCREASE_STEPS)]
        coarse_grid_used = True
        message = (
            f"Initial projected candidate scoring {projected_seconds:.1f}s exceeds "
            f"{MAX_PROJECTED_SECONDS}s; coarsening photo-quality increments to "
            f"{selected_quality_steps}."
        )
        print(message)
        action_space = ActionSpace(prepared, quality_steps=tuple(selected_quality_steps))
        candidate_map = _make_candidate_map(stalled, action_space)
        total_candidates = sum(len(frame) for frame in candidate_map.values())
        benchmark_rows, benchmark_seconds = _score_five_car_sample(
            crossfit, candidate_map
        )
        projected_seconds = (
            benchmark_seconds * total_candidates / benchmark_rows
            if benchmark_rows
            else 0.0
        )
    else:
        action_space = default_space

    print(
        f"Runtime benchmark: {benchmark_rows} candidates in "
        f"{benchmark_seconds:.2f}s; projected {projected_seconds:.1f}s total."
    )

    predictions_by_vin: dict[str, pd.DataFrame] = {}
    records: list[dict[str, Any]] = []
    stalled_by_vin = stalled.set_index(stalled["vin_id"].astype(str), drop=False)
    all_candidates = _concat_candidates(candidate_map)
    median_scored, _ = _score_both_models(crossfit, all_candidates)
    fallback_vins: set[str] = set()
    for vin, candidates in median_scored.groupby("vin_id", sort=False):
        car = stalled_by_vin.loc[str(vin)]
        target = target_for_car(car)
        preliminary = choose_fix_plan(
            candidates,
            target=target,
            top_bucket=str(car["top_bucket"]),
        )
        baseline_capped = bool(
            candidates.loc[
                candidates["effort"].astype(float) == 0,
                ["capped_rsf", "capped_cox"],
            ].any().any()
        )
        chosen = preliminary["candidate"]
        if baseline_capped or bool(chosen["capped_rsf"]) or bool(
            chosen["capped_cox"]
        ):
            fallback_vins.add(str(vin))
    if fallback_vins:
        rmst_candidates = median_scored.loc[
            median_scored["vin_id"].astype(str).isin(fallback_vins)
        ].copy()
        rmst_scored, _ = _score_both_models(
            crossfit, rmst_candidates, method="rmst"
        )
        rmst_by_vin = {
            str(vin): frame.copy()
            for vin, frame in rmst_scored.groupby("vin_id", sort=False)
        }
    else:
        rmst_by_vin = {}

    for vin, median_candidates in median_scored.groupby("vin_id", sort=False):
        vin = str(vin)
        used_rmst = vin in fallback_vins
        scored = rmst_by_vin[vin] if used_rmst else median_candidates
        car = stalled_by_vin.loc[vin]
        target = target_for_car(car)
        selection = choose_fix_plan(
            scored,
            target=target,
            gap_tolerance=GAP_TOLERANCE_DAYS,
            safety_margin=SAFETY_MARGIN_DAYS,
            require_cox_agreement=REQUIRE_COX_AGREEMENT,
            top_bucket=str(car["top_bucket"]),
        )
        chosen = selection["candidate"]
        before = float(selection["T_hat_before"])
        after = float(chosen["T_hat"])
        saved = before - after
        cox_before = float(selection["T_hat_cox_before"])
        cox_after = float(chosen["T_hat_cox"])
        cox_saved = cox_before - cox_after
        close_limit = target - SAFETY_MARGIN_DAYS
        rsf_closes = after <= close_limit
        cox_closes = cox_after <= close_limit
        predictions_by_vin[vin] = scored

        if (
            selection["decision"] == "QUEUE_FIX"
            and saved >= MIN_DAYS_SAVED
            and rsf_closes
            and cox_closes
        ):
            confidence = "high"
        elif (
            selection["reason"] == "MODELS_DISAGREE"
            or selection["decision"] == "QUEUE_FIX_AND_REVIEW"
        ):
            confidence = "low"
        elif saved >= 2.5 and cox_saved >= 2.5:
            confidence = "moderate"
        else:
            confidence = "low"
        plan = {
            "vin_id": vin,
            "decision": selection["decision"],
            "reason": selection["reason"],
            "top_bucket": str(car["top_bucket"]),
            "T_hat_before": before,
            "T_hat_after": after,
            "cox_T_hat_before": cox_before,
            "cox_T_hat_after": cox_after,
            "T_target": float(target),
            "T_target_peer_mean": float(car["peer_target_uncapped"]),
            "target_mode": TARGET_MODE,
            "gap_tolerance_days": float(GAP_TOLERANCE_DAYS),
            "safety_margin_days": float(SAFETY_MARGIN_DAYS),
            "require_cox_agreement": bool(REQUIRE_COX_AGREEMENT),
            "edits": list(chosen["edits"]),
            "effort": float(chosen["effort"]),
            "days_saved_rsf": float(saved),
            "days_saved_cox": float(cox_saved),
            "confidence": confidence,
            "used_rmst": bool(used_rmst),
            "rsf_closes_with_margin": bool(rsf_closes),
            "cox_closes_with_margin": bool(cox_closes),
            "gap": float(selection["gap"]),
            "gap_remaining": max(0.0, after - target),
            "n_candidates": int(len(scored)),
            "edited_feature_count": int(chosen["edited_feature_count"]),
            "has_nonprice_closing_candidate": bool(
                (
                    (scored["T_hat"].astype(float) <= close_limit)
                    & (scored["T_hat_cox"].astype(float) <= close_limit)
                ).any()
            ),
            "minimum_closing_effort": (
                float(
                    scored.loc[
                        (scored["T_hat"].astype(float) <= close_limit)
                        & (scored["T_hat_cox"].astype(float) <= close_limit),
                        "effort",
                    ].min()
                )
                if (
                    (
                        (scored["T_hat"].astype(float) <= close_limit)
                        & (scored["T_hat_cox"].astype(float) <= close_limit)
                    ).any()
                )
                else None
            ),
            "selected_feature_values": {
                feature: (
                    chosen[feature].item()
                    if hasattr(chosen[feature], "item")
                    else chosen[feature]
                )
                for feature in (
                    "photo_count",
                    "angle_coverage",
                    "photo_quality_score",
                    "missing_specs_count",
                    "has_inspection_report",
                    "spec_completeness_pct",
                )
            },
        }
        plan["narrative"] = render_fix_narrative(plan)
        records.append(plan)

    sensitivity = _sensitivity_table(predictions_by_vin, stalled_by_vin)
    total_runtime = time.perf_counter() - started
    summary = {
        "n_stalled": len(records),
        "decision_counts": pd.Series([item["decision"] for item in records])
        .value_counts()
        .reindex(DECISIONS, fill_value=0)
        .astype(int)
        .to_dict(),
        "reason_counts": pd.Series([item["reason"] for item in records])
        .value_counts()
        .sort_index()
        .astype(int)
        .to_dict(),
        "mean_effort_by_decision": {
            decision: float(
                pd.DataFrame(records).loc[
                    pd.DataFrame(records)["decision"] == decision, "effort"
                ].mean()
            )
            if any(item["decision"] == decision for item in records)
            else None
            for decision in DECISIONS
        },
        "mean_days_saved_rsf_by_decision": {
            decision: float(
                pd.DataFrame(records).loc[
                    pd.DataFrame(records)["decision"] == decision,
                    "days_saved_rsf",
                ].mean()
            )
            if any(item["decision"] == decision for item in records)
            else None
            for decision in DECISIONS
        },
        "mean_days_saved_cox_by_decision": {
            decision: float(
                pd.DataFrame(records).loc[
                    pd.DataFrame(records)["decision"] == decision,
                    "days_saved_cox",
                ].mean()
            )
            if any(item["decision"] == decision for item in records)
            else None
            for decision in DECISIONS
        },
        "effort_cost_per_unit": EFFORT_COST_PER_UNIT,
        "low_effort_max": LOW_EFFORT_MAX,
        "min_days_saved": MIN_DAYS_SAVED,
        "target_mode": TARGET_MODE,
        "gap_tolerance_days": GAP_TOLERANCE_DAYS,
        "safety_margin_days": SAFETY_MARGIN_DAYS,
        "require_cox_agreement": REQUIRE_COX_AGREEMENT,
        "target_days_fixed_comparison": T_NORMAL_DAYS,
        "action_grid": {
            "angle_coverage_max_observed_among_sold": (
                action_space.max_sold_angle_coverage
            ),
            "photo_quality_cap_sold_q90": action_space.photo_quality_cap,
            "photo_quality_steps": selected_quality_steps,
            "coarsened_for_runtime": coarse_grid_used,
        },
        "runtime_benchmark": {
            "sample_candidates": int(benchmark_rows),
            "sample_seconds": float(benchmark_seconds),
            "projected_total_seconds": float(projected_seconds),
            "actual_total_seconds": float(total_runtime),
            "projection_limit_seconds": MAX_PROJECTED_SECONDS,
        },
        "total_candidates": int(total_candidates),
        "sensitivity": sensitivity,
        "method": (
            "Each candidate is routed through the VIN's held-out fold RSF and Cox "
            "models. Peer-parity targets use the mean T_hat(ref) from five saved "
            "peers, capped at T_NORMAL_DAYS. Median time is used unless a baseline "
            "or selected prediction is capped; then both models use RMST for that VIN."
        ),
    }
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    plans_frame = pd.DataFrame(records)
    output_json.write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    parquet_frame = plans_frame.copy()
    parquet_frame["selected_feature_values"] = parquet_frame[
        "selected_feature_values"
    ].map(lambda value: json.dumps(value, allow_nan=False))
    parquet_frame.to_parquet(output_parquet, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Saved plans: {output_parquet} and {output_json}")
    return summary


def main() -> None:
    run_fix()


if __name__ == "__main__":
    main()
