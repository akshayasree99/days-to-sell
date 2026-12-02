"""Post-hoc Fix plan validation against synthetic truth and oracle actions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    EDITABLE_NON_PRICE,
    GAP_TOLERANCE_DAYS,
    LOW_EFFORT_MAX,
    PROJECT_ROOT,
    PROJECT_CONFIG,
    TARGET_MODE,
    T_NORMAL_DAYS,
)
from src.common.true_model import true_median_days
from src.detect.crossfit import CROSSFIT_FEATURES_PATH, FOLDS_PATH, CrossFittedRSF
from src.fix.actions import ActionSpace
from src.fix.engine import (
    EXPLANATIONS_PATH,
    FIX_PLANS_JSON_PATH,
    INVENTORY_PATH,
    TARGET_MODES,
    _score_both_models,
    choose_fix_plan,
    target_for_car,
)

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
EXPLANATION_VALIDATION_PATH = PROJECT_ROOT / "models" / "explanation_validation.json"
FIX_SUMMARY_PATH = PROJECT_ROOT / "models" / "fix_summary.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "fix_validation.json"

DECISION_ORDER = (
    "QUEUE_FIX",
    "QUEUE_FIX_AND_REVIEW",
    "FLAG_FOR_MANAGER_REVIEW",
)
BUCKETS = ("photo", "listing", "price", "other")


def _equal_action(
    candidates: pd.DataFrame,
    values: dict[str, Any],
) -> pd.Series:
    mask = np.ones(len(candidates), dtype=bool)
    for feature in EDITABLE_NON_PRICE:
        expected = values[feature]
        actual = candidates[feature].to_numpy()
        if feature == "has_inspection_report":
            mask &= actual.astype(bool) == bool(expected)
        else:
            mask &= np.isclose(
                pd.to_numeric(candidates[feature]).to_numpy(dtype=float),
                float(expected),
                atol=1e-8,
                rtol=0.0,
            )
    matched = candidates.loc[mask]
    if len(matched) != 1:
        raise ValueError(
            "The selected action was not uniquely reproduced from the configured grid."
        )
    return matched.iloc[0]


def _true_position(frame: pd.DataFrame, truth: dict[str, Any]) -> np.ndarray:
    fair_by_vin = truth["fair_price_model"]["price_fair_true_by_vin"]
    fair = frame["vin_id"].astype(str).map(fair_by_vin)
    if fair.isna().any():
        raise ValueError("Ground truth is missing one or more fair prices.")
    return (
        frame["price_ask"].to_numpy(dtype=float) - fair.to_numpy(dtype=float)
    ) / fair.to_numpy(dtype=float)


def _count_edits(plans: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for plan in plans:
        for edit in plan["edits"]:
            feature = edit.split(":", maxsplit=1)[0]
            counts[feature] = counts.get(feature, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _grouped_means(plans: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    result: dict[str, dict[str, float | int | None]] = {}
    for decision in DECISION_ORDER:
        subset = plans.loc[plans["decision"] == decision]
        result[decision] = {
            "n": int(len(subset)),
            "mean_effort": (
                float(subset["effort"].mean()) if len(subset) else None
            ),
            "mean_predicted_days_saved": (
                float(subset["days_saved_rsf"].mean()) if len(subset) else None
            ),
            "mean_predicted_cox_days_saved": (
                float(subset["days_saved_cox"].mean()) if len(subset) else None
            ),
            "mean_true_days_saved": (
                float(subset["true_days_saved"].mean()) if len(subset) else None
            ),
        }
    return result


def run_fix_validation(
    *,
    inventory_path: Path = INVENTORY_PATH,
    plans_path: Path = FIX_PLANS_JSON_PATH,
    truth_path: Path = TRUTH_PATH,
    output_path: Path = OUTPUT_PATH,
    features_path: Path = CROSSFIT_FEATURES_PATH,
    explanation_path: Path = EXPLANATIONS_PATH,
    explanation_validation_path: Path = EXPLANATION_VALIDATION_PATH,
    summary_path: Path = FIX_SUMMARY_PATH,
) -> dict[str, Any]:
    """Validate chosen and oracle plans; ground truth is strictly post-hoc."""
    inventory = pd.read_parquet(inventory_path)
    features = pd.read_parquet(features_path)
    explanations = pd.read_parquet(explanation_path)
    prepared = inventory.merge(
        features,
        on="vin_id",
        how="left",
        validate="one_to_one",
    ).merge(
        explanations[["vin_id", "top_bucket", "peers_json"]],
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    action_space = ActionSpace(
        prepared,
        quality_steps=tuple(summary["action_grid"]["photo_quality_steps"]),
    )
    prepared_by_vin = prepared.set_index(prepared["vin_id"].astype(str), drop=False)
    true_position_by_vin = pd.Series(
        _true_position(prepared, truth),
        index=prepared["vin_id"].astype(str),
    )
    prepared["true_price_position"] = prepared["vin_id"].astype(str).map(
        true_position_by_vin
    )
    truth_medians = true_median_days(
        prepared,
        truth,
        true_price_positions=prepared["true_price_position"].to_numpy(dtype=float),
    )
    true_median_by_vin = pd.Series(
        truth_medians.to_numpy(dtype=float),
        index=prepared["vin_id"].astype(str),
    )

    peer_true_mean: dict[str, float] = {}
    for plan in plans:
        vin = str(plan["vin_id"])
        peer_records = json.loads(
            str(prepared_by_vin.loc[vin, "peers_json"])
        )
        peer_vins = [str(peer["vin_id"]) for peer in peer_records]
        if len(peer_vins) != 5:
            raise ValueError(f"Expected five saved peer VINs for {vin}.")
        missing_peers = sorted(set(peer_vins) - set(true_median_by_vin.index))
        if missing_peers:
            raise ValueError(f"Missing true peer rows for {vin}: {missing_peers}")
        peer_true_mean[vin] = float(
            np.mean([true_median_by_vin.loc[peer_vin] for peer_vin in peer_vins])
        )

    def true_target(vin: str, mode: str) -> float:
        if mode == "fixed_t_normal":
            return float(T_NORMAL_DAYS)
        return min(float(T_NORMAL_DAYS), peer_true_mean[vin])

    plan_by_vin = {str(plan["vin_id"]): plan for plan in plans}
    all_candidate_rows: list[pd.DataFrame] = []
    for vin in plan_by_vin:
        car = prepared_by_vin.loc[vin]
        candidates = action_space.enumerate(car)
        candidates["vin_id"] = vin
        candidates["fold"] = int(car["fold"])
        candidates["candidate_id"] = np.arange(len(candidates), dtype=np.int64)
        all_candidate_rows.append(candidates)

    all_candidates = pd.concat(all_candidate_rows, ignore_index=True, sort=False)
    all_candidates["true_price_position"] = all_candidates["vin_id"].astype(str).map(
        true_position_by_vin
    )
    all_candidates["true_T_hat"] = true_median_days(
        all_candidates,
        truth,
        true_price_positions=all_candidates["true_price_position"].to_numpy(dtype=float),
    ).to_numpy(dtype=float)
    crossfit = CrossFittedRSF.load()
    scored_candidates, candidate_scoring_seconds = _score_both_models(
        crossfit, all_candidates
    )
    rmst_vins = {
        str(plan["vin_id"])
        for plan in plans
        if bool(plan.get("used_rmst", False))
    }
    if rmst_vins:
        median_subset = scored_candidates.loc[
            ~scored_candidates["vin_id"].astype(str).isin(rmst_vins)
        ]
        rmst_subset = all_candidates.loc[
            all_candidates["vin_id"].astype(str).isin(rmst_vins)
        ]
        rmst_scored, rmst_seconds = _score_both_models(
            crossfit, rmst_subset, method="rmst"
        )
        scored_candidates = pd.concat(
            [median_subset, rmst_scored], ignore_index=True, sort=False
        )
        candidate_scoring_seconds += rmst_seconds
    scored_candidates["true_price_position"] = scored_candidates[
        "vin_id"
    ].astype(str).map(true_position_by_vin)
    scored_candidates["true_T_hat"] = true_median_days(
        scored_candidates,
        truth,
        true_price_positions=scored_candidates[
            "true_price_position"
        ].to_numpy(dtype=float),
    ).to_numpy(dtype=float)
    candidates_by_vin = {
        str(vin): frame.copy()
        for vin, frame in scored_candidates.groupby("vin_id", sort=False)
    }

    explanation_validation = json.loads(
        explanation_validation_path.read_text(encoding="utf-8")
    )
    true_top_by_vin = {
        str(row["vin_id"]): max(
            BUCKETS,
            key=lambda bucket: abs(float(row[f"true_{bucket}"])),
        )
        for row in explanation_validation["validation_rows"]
    }

    oracle_records: list[dict[str, Any]] = []
    plan_frame_records: list[dict[str, Any]] = []
    for vin, plan in plan_by_vin.items():
        candidates = candidates_by_vin[vin]
        car = prepared_by_vin.loc[vin]
        chosen = _equal_action(candidates, plan["selected_feature_values"])
        true_before = float(true_median_by_vin.loc[vin])
        true_after = float(chosen["true_T_hat"])
        true_saved = true_before - true_after
        actual_target = true_target(vin, str(plan["target_mode"]))
        detail = {
            "vin_id": vin,
            "true_T_hat_before": true_before,
            "true_T_hat_after": true_after,
            "true_days_saved": true_saved,
            "true_closes_gap": bool(
                true_before > actual_target and true_after <= actual_target
            ),
            "true_closes_peer_gap": bool(
                true_before > true_target(vin, "peer_parity")
                and true_after <= true_target(vin, "peer_parity")
            ),
            "predicted_days_saved": float(plan["days_saved_rsf"]),
            "predicted_days_saved_cox": float(plan["days_saved_cox"]),
            "true_target_peer_parity": true_target(vin, "peer_parity"),
            "true_target_fixed_t_normal": true_target(vin, "fixed_t_normal"),
            "true_top_bucket": true_top_by_vin.get(vin),
        }
        merged_plan = {**plan, **detail}
        plan_frame_records.append(merged_plan)

        true_candidates = candidates.copy()
        true_candidates["T_hat"] = true_candidates["true_T_hat"].astype(float)
        true_candidates["T_hat_cox"] = true_candidates["true_T_hat"].astype(float)
        true_candidates["top_bucket"] = true_top_by_vin.get(vin)
        for mode in TARGET_MODES:
            oracle_target = true_target(vin, mode)
            result = choose_fix_plan(
                true_candidates,
                target=oracle_target,
                budget=LOW_EFFORT_MAX,
                gap_tolerance=GAP_TOLERANCE_DAYS,
                safety_margin=0.0,
                require_cox_agreement=False,
                top_bucket=true_top_by_vin.get(vin),
            )
            if mode == "peer_parity":
                oracle_records.append(
                    {
                        "vin_id": vin,
                        "oracle_decision": result["decision"],
                        "oracle_reason": result["reason"],
                        "oracle_target": oracle_target,
                        "oracle_effort": float(result["candidate"]["effort"]),
                        "oracle_true_days_saved": float(result["days_saved"]),
                        "oracle_closes_gap": bool(
                            result["candidate"]["T_hat"] <= oracle_target
                            and result["decision"] == "QUEUE_FIX"
                        ),
                        "oracle_peer_parity_decision": result["decision"],
                    }
                )
            else:
                oracle_records[-1]["oracle_fixed_t_normal_decision"] = (
                    result["decision"]
                )

    plan_frame = pd.DataFrame(plan_frame_records)
    oracle_frame = pd.DataFrame(oracle_records)
    plan_frame = plan_frame.merge(oracle_frame, on="vin_id", validate="one_to_one")
    if plan_frame["true_top_bucket"].isna().any():
        raise ValueError("Ground-truth attribution top bucket missing for Fix VINs.")

    default_oracle_closable = plan_frame.loc[
        plan_frame["oracle_decision"] == "QUEUE_FIX"
    ]
    model_queue = plan_frame.loc[plan_frame["decision"] == "QUEUE_FIX"]
    combined_queue = plan_frame.loc[
        plan_frame["decision"].isin(["QUEUE_FIX", "QUEUE_FIX_AND_REVIEW"])
    ]

    def share_true_closure(frame: pd.DataFrame) -> float | None:
        return float(frame["true_closes_gap"].mean()) if len(frame) else None

    def confusion_for(oracle_column: str) -> dict[str, dict[str, int]]:
        confusion_matrix = pd.crosstab(
            pd.Categorical(plan_frame["decision"], categories=DECISION_ORDER),
            pd.Categorical(plan_frame[oracle_column], categories=DECISION_ORDER),
            dropna=False,
        ).reindex(index=DECISION_ORDER, columns=DECISION_ORDER, fill_value=0)
        return {
            decision: {
                oracle: int(confusion_matrix.loc[decision, oracle])
                for oracle in DECISION_ORDER
            }
            for decision in DECISION_ORDER
        }

    def bucket_cross_tab(column: str) -> dict[str, dict[str, Any]]:
        table = pd.crosstab(plan_frame[column], plan_frame["decision"]).reindex(
            columns=DECISION_ORDER, fill_value=0
        )
        return {
            str(bucket): {
                "n": int(table.loc[bucket].sum()),
                "by_decision": {
                    decision: {
                        "n": int(table.loc[bucket, decision]),
                        "noisy_cell_warning": bool(table.loc[bucket, decision] < 30),
                    }
                    for decision in DECISION_ORDER
                },
            }
            for bucket in table.index
        }

    selected_savings = plan_frame[
        ["predicted_days_saved", "true_days_saved"]
    ].copy()
    selected_positive = selected_savings.loc[selected_savings["true_days_saved"] > 0]
    selected_ratio = (
        float(selected_savings["predicted_days_saved"].sum()
              / selected_savings["true_days_saved"].sum())
        if abs(float(selected_savings["true_days_saved"].sum())) > 1e-12
        else None
    )
    margin_sweep: list[dict[str, Any]] = []
    for margin in (0.0, 3.0, 5.0, 8.0):
        for require_cox in (False, True):
            queued_rows: list[dict[str, Any]] = []
            for vin, candidates in candidates_by_vin.items():
                plan = plan_by_vin[vin]
                selected = choose_fix_plan(
                    candidates,
                    target=float(plan["T_target"]),
                    budget=LOW_EFFORT_MAX,
                    gap_tolerance=GAP_TOLERANCE_DAYS,
                    safety_margin=margin,
                    require_cox_agreement=require_cox,
                    top_bucket=str(plan["top_bucket"]),
                )
                chosen = selected["candidate"]
                if selected["decision"] == "QUEUE_FIX":
                    true_after = float(chosen["true_T_hat"])
                    true_close = (
                        true_after <= true_target(vin, TARGET_MODE)
                        and float(true_median_by_vin.loc[vin])
                        > true_target(vin, TARGET_MODE)
                    )
                    queued_rows.append(
                        {
                            "vin_id": vin,
                            "true_close": true_close,
                        }
                    )
            recall = (
                sum(row["vin_id"] in set(default_oracle_closable["vin_id"]) for row in queued_rows)
                / len(default_oracle_closable)
                if len(default_oracle_closable)
                else None
            )
            margin_sweep.append(
                {
                    "safety_margin_days": margin,
                    "require_cox_agreement": require_cox,
                    "n_queue_fix": len(queued_rows),
                    "false_comfort_rate": (
                        1.0 - float(np.mean([row["true_close"] for row in queued_rows]))
                        if queued_rows
                        else None
                    ),
                    "oracle_closability_recall": recall,
                    "post_hoc_only": True,
                }
            )

    sensitivity_oracle_counts: dict[str, dict[str, int]] = {}
    for mode in TARGET_MODES:
        column = (
            "oracle_peer_parity_decision"
            if mode == "peer_parity"
            else "oracle_fixed_t_normal_decision"
        )
        sensitivity_oracle_counts[mode] = {
            decision: int((plan_frame[column] == decision).sum())
            for decision in DECISION_ORDER
        }

    default_confusion = confusion_for("oracle_decision")
    feature_to_bucket = {
        feature: bucket.lower()
        for bucket, features_in_bucket in PROJECT_CONFIG.feature_groups.items()
        if bucket != "EDITABLE_NON_PRICE"
        for feature in features_in_bucket
    }
    explanation_by_vin = explanations.set_index(
        explanations["vin_id"].astype(str), drop=False
    )
    edit_instances = 0
    positive_bucket_edits = 0
    top_bucket_edits = 0
    for plan in plans:
        vin = str(plan["vin_id"])
        exp = explanation_by_vin.loc[vin]
        for edit in plan["edits"]:
            feature = edit.split(":", maxsplit=1)[0]
            bucket = feature_to_bucket.get(feature)
            if bucket not in BUCKETS:
                continue
            edit_instances += 1
            phi = float(exp[f"phi_{bucket}"])
            positive_bucket_edits += int(phi > 0)
            top_bucket_edits += int(bucket == plan["top_bucket"])

    per_vin_candidate_rows = []
    for vin, candidates in candidates_by_vin.items():
        base = candidates.loc[candidates["effort"].astype(float) == 0].iloc[0]
        values = candidates.copy()
        for model_name, col in (
            ("rsf", "T_hat"),
            ("cox", "T_hat_cox"),
            ("true", "true_T_hat"),
        ):
            values[f"days_saved_{model_name}"] = (
                float(base[col]) - values[col].astype(float)
            )
        per_vin_candidate_rows.append(values)
    all_candidate_savings = pd.concat(per_vin_candidate_rows, ignore_index=True)
    all_candidates_predicted = all_candidate_savings["days_saved_rsf"]
    all_candidates_true = all_candidate_savings["days_saved_true"]
    all_candidate_ratio = (
        float(all_candidates_predicted.sum() / all_candidates_true.sum())
        if abs(float(all_candidates_true.sum())) > 1e-12
        else None
    )
    all_candidate_mae = float(
        np.mean(np.abs(all_candidates_predicted - all_candidates_true))
    )
    all_candidate_summary = {
        "n_candidate_rows": int(len(all_candidate_savings)),
        "mean_rsf_days_saved": float(all_candidates_predicted.mean()),
        "mean_cox_days_saved": float(all_candidate_savings["days_saved_cox"].mean()),
        "mean_true_days_saved": float(all_candidates_true.mean()),
        "rsf_to_true_ratio_of_sums": all_candidate_ratio,
        "rsf_true_savings_mae_days": all_candidate_mae,
        "selection_bias": {
            "selected_rsf_to_true_ratio_of_sums": selected_ratio,
            "selected_mean_rsf_days_saved": float(
                plan_frame["predicted_days_saved"].mean()
            ),
            "selected_mean_true_days_saved": float(
                plan_frame["true_days_saved"].mean()
            ),
            "candidate_mean_rsf_days_saved": float(all_candidates_predicted.mean()),
            "candidate_mean_true_days_saved": float(all_candidates_true.mean()),
        },
    }

    recommended_edits = _count_edits(plans)
    summary_out = {
        "n_plans": int(len(plan_frame)),
        "candidate_prediction_runtime_seconds": float(candidate_scoring_seconds),
        "decision_counts": {
            decision: int((plan_frame["decision"] == decision).sum())
            for decision in DECISION_ORDER
        },
        "reason_counts": {
            str(reason): int(count)
            for reason, count in plan_frame["reason"].value_counts().items()
        },
        "mean_by_decision": _grouped_means(plan_frame),
        "most_recommended_edits": recommended_edits,
        "oracle_decision_counts_by_target_mode": sensitivity_oracle_counts,
        "true_validation": {
            "false_comfort_queue_fix_only": (
                1.0 - share_true_closure(model_queue)
                if len(model_queue)
                else None
            ),
            "false_comfort_queue_and_queue_review": (
                1.0 - share_true_closure(combined_queue)
                if len(combined_queue)
                else None
            ),
            "queue_fix_true_closure_share": share_true_closure(model_queue),
            "combined_queued_true_closure_share": share_true_closure(combined_queue),
            "selected_true_savings_at_least_5_share": float(
                (plan_frame["true_days_saved"] >= 5).mean()
            ),
            "selected_savings": {
                "predicted_sum_days": float(
                    plan_frame["predicted_days_saved"].sum()
                ),
                "true_sum_days": float(plan_frame["true_days_saved"].sum()),
                "predicted_to_true_ratio_of_totals": selected_ratio,
                "mean_predicted_days": float(
                    plan_frame["predicted_days_saved"].mean()
                ),
                "mean_true_days": float(plan_frame["true_days_saved"].mean()),
                "mean_per_plan_ratio_when_true_positive": (
                    float(
                        (
                            selected_positive["predicted_days_saved"]
                            / selected_positive["true_days_saved"]
                        ).replace([np.inf, -np.inf], np.nan).dropna().mean()
                    )
                    if len(selected_positive)
                    else None
                ),
            },
            "all_candidate_savings": all_candidate_summary,
            "oracle_closability_recall": (
                float(model_queue["vin_id"].isin(
                    default_oracle_closable["vin_id"]
                ).sum() / len(default_oracle_closable))
                if len(default_oracle_closable)
                else None
            ),
            "oracle_closable_count": int(len(default_oracle_closable)),
            "decision_confusion_peer_parity_model_rows_oracle_columns": default_confusion,
            "effort_ratio_model_to_oracle_when_both_close": {
                "n": int(
                    (
                        (plan_frame["decision"] == "QUEUE_FIX")
                        & (plan_frame["oracle_decision"] == "QUEUE_FIX")
                        & (plan_frame["oracle_effort"] > 0)
                    ).sum()
                ),
                "mean": (
                    float(
                        (
                            plan_frame.loc[
                                (plan_frame["decision"] == "QUEUE_FIX")
                                & (plan_frame["oracle_decision"] == "QUEUE_FIX")
                                & (plan_frame["oracle_effort"] > 0),
                                "effort",
                            ]
                            / plan_frame.loc[
                                (plan_frame["decision"] == "QUEUE_FIX")
                                & (plan_frame["oracle_decision"] == "QUEUE_FIX")
                                & (plan_frame["oracle_effort"] > 0),
                                "oracle_effort",
                            ]
                        ).mean()
                    )
                    if (
                        (plan_frame["decision"] == "QUEUE_FIX")
                        & (plan_frame["oracle_decision"] == "QUEUE_FIX")
                        & (plan_frame["oracle_effort"] > 0)
                    ).any()
                    else None
                ),
            },
            "margin_x_cox_agreement_sweep": margin_sweep,
            "explain_fix_consistency": {
                "edit_feature_instances": edit_instances,
                "share_edits_in_positive_phi_bucket": (
                    positive_bucket_edits / edit_instances if edit_instances else None
                ),
                "share_edits_in_car_top_bucket": (
                    top_bucket_edits / edit_instances if edit_instances else None
                ),
            },
        },
        "top_bucket_by_decision": {
            "rsf": bucket_cross_tab("top_bucket"),
            "true": bucket_cross_tab("true_top_bucket"),
        },
        "sensitivity": summary["sensitivity"],
        "candidate_decision_scoring": {
            "target_mode_for_model_decisions": TARGET_MODE,
            "gap_tolerance_days": GAP_TOLERANCE_DAYS,
            "safety_margin_days_default": summary["safety_margin_days"],
            "require_cox_agreement_default": summary["require_cox_agreement"],
        },
        "notes": [
            "True oracle peer-parity targets are the mean true median of the exact five saved peers, capped at 80 days; fixed-target oracle uses 80 days.",
            "Oracle uses the identical action grid and effort budget with a margin-free close test. Ground truth and oracle are post-hoc only.",
            "Cells with fewer than 30 cars are noisy estimates; this is synthetic data, not evidence of real-world performance.",
        ],
        "per_vin": plan_frame.replace({np.nan: None}).to_dict(orient="records"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary_out, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary_out.items() if key != "per_vin"}, indent=2))
    print(f"Saved post-hoc Fix validation: {output_path}")
    return summary_out


def main() -> None:
    run_fix_validation()


if __name__ == "__main__":
    main()
