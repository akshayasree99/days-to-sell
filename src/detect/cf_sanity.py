"""Pre-Phase-4 counterfactual checks for non-price inventory edits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import (
    COUNTERFACTUAL_EDIT_STEPS,
    DETECT_MODEL,
    FEATURE_COUPLINGS,
    PERMITTED_RANGES,
    PROJECT_ROOT,
)
from src.common.fair_value import FairValueModel
from src.common.schema import validate_inventory_df
from src.detect.evaluate import _true_medians_and_survival
from src.detect.stall import MODEL_PATHS, days_saved
from src.detect.train import DATA_PATH, split_inventory

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "counterfactual_sanity.json"
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "counterfactual_sanity.png"
EDITABLE_FEATURES = (
    "photo_count",
    "angle_coverage",
    "photo_quality_score",
    "missing_specs_count",
    "has_inspection_report",
    "spec_completeness_pct",
)
NEAR_ZERO_DAYS = 1.0
PLATEAU_DAYS = 1.0
COUPLED_FEATURES = {
    feature: partner for first, second in FEATURE_COUPLINGS
    for feature, partner in ((first, second), (second, first))
}


def _edit_one_feature(frame: pd.DataFrame, feature: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible originals and a feasible, beneficial edit for one feature."""
    bounds = PERMITTED_RANGES[feature]
    edited = frame.copy()
    if feature == "photo_count":
        eligible = frame[feature] < bounds[1]
        edited.loc[eligible, feature] = np.minimum(
            frame.loc[eligible, feature].to_numpy(dtype=float)
            + COUNTERFACTUAL_EDIT_STEPS[feature],
            bounds[1],
        )
        partner = COUPLED_FEATURES.get(feature)
        if partner == "angle_coverage":
            edited.loc[eligible, feature] = np.maximum(
                edited.loc[eligible, feature].to_numpy(dtype=float),
                frame.loc[eligible, partner].to_numpy(dtype=float),
            )
    elif feature == "angle_coverage":
        eligible = frame[feature] < bounds[1]
        edited.loc[eligible, feature] = np.minimum(
            frame.loc[eligible, feature].to_numpy(dtype=float)
            + COUNTERFACTUAL_EDIT_STEPS[feature],
            bounds[1],
        )
        partner = COUPLED_FEATURES.get(feature)
        if partner == "photo_count":
            edited.loc[eligible, partner] = np.maximum(
                frame.loc[eligible, partner].to_numpy(dtype=float),
                edited.loc[eligible, feature].to_numpy(dtype=float),
            )
    elif feature == "photo_quality_score":
        eligible = frame[feature] < bounds[1]
        edited.loc[eligible, feature] = np.minimum(
            frame.loc[eligible, feature].to_numpy(dtype=float)
            + COUNTERFACTUAL_EDIT_STEPS[feature],
            bounds[1],
        )
    elif feature == "missing_specs_count":
        eligible = frame[feature] > bounds[0]
        edited.loc[eligible, feature] = (
            frame.loc[eligible, feature] - COUNTERFACTUAL_EDIT_STEPS[feature]
        )
        partner = COUPLED_FEATURES.get(feature)
        if partner == "spec_completeness_pct":
            edited.loc[eligible, partner] = np.minimum(
                frame.loc[eligible, partner].to_numpy(dtype=float)
                + COUNTERFACTUAL_EDIT_STEPS[partner],
                PERMITTED_RANGES[partner][1],
            )
    elif feature == "has_inspection_report":
        eligible = ~frame[feature].astype(bool)
        edited.loc[eligible, feature] = (
            frame.loc[eligible, feature].astype(float)
            + COUNTERFACTUAL_EDIT_STEPS[feature]
            >= bounds[1]
        )
    elif feature == "spec_completeness_pct":
        eligible = (frame[feature] < bounds[1]) | (frame["missing_specs_count"] > 0)
        edited.loc[eligible, feature] = np.minimum(
            frame.loc[eligible, feature].to_numpy(dtype=float)
            + COUNTERFACTUAL_EDIT_STEPS[feature],
            bounds[1],
        )
        partner = COUPLED_FEATURES.get(feature)
        if partner == "missing_specs_count":
            editable_missing = eligible & (frame[partner] > 0)
            edited.loc[editable_missing, partner] = (
                frame.loc[editable_missing, partner]
                - COUNTERFACTUAL_EDIT_STEPS[partner]
            )
    else:
        raise ValueError(f"Unsupported editable feature: {feature}")

    original_rows = frame.loc[eligible].copy()
    edited_rows = edited.loc[eligible].copy()
    if not original_rows.index.equals(edited_rows.index):
        raise RuntimeError(f"Counterfactual edit index mismatch for {feature}.")
    if not np.array_equal(
        original_rows["price_ask"].to_numpy(),
        edited_rows["price_ask"].to_numpy(),
    ):
        raise RuntimeError("Counterfactuals must keep price_ask fixed.")
    if not np.array_equal(
        original_rows["price_position"].to_numpy(),
        edited_rows["price_position"].to_numpy(),
    ):
        raise RuntimeError("Counterfactuals must keep price_position fixed.")
    if feature in {"photo_count", "angle_coverage"} and (
        edited_rows["angle_coverage"] > edited_rows["photo_count"]
    ).any():
        raise RuntimeError("Counterfactual photo count must cover angle count.")
    if feature in {"missing_specs_count", "spec_completeness_pct"}:
        if (
            edited_rows["missing_specs_count"] > original_rows["missing_specs_count"]
        ).any():
            raise RuntimeError("A beneficial listing edit cannot add missing specs.")
    return original_rows, edited_rows


def run_counterfactual_sanity(
    data_path: Path = DATA_PATH,
    truth_path: Path = TRUTH_PATH,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Measure edit effects only on unsold outer-test cars; never tune models."""
    if DETECT_MODEL != "rsf":
        raise ValueError(
            "Counterfactual sanity is specified for the configured production RSF."
        )
    inventory = pd.read_parquet(data_path)
    validate_inventory_df(inventory)
    _, test_df = split_inventory(inventory)
    test_unsold = test_df.loc[~test_df["sold"]].copy()
    if test_unsold.empty:
        raise ValueError("No unsold held-out rows are available for counterfactual checks.")
    production_path = model_path or MODEL_PATHS[DETECT_MODEL]
    bundle = joblib.load(production_path)
    fair_model = FairValueModel.load()
    known_fair = bundle.get("fair_values_by_vin", {})
    test_fair = test_unsold["vin_id"].astype(str).map(known_fair).astype(float)
    missing_fair = test_fair.isna()
    if missing_fair.any():
        test_fair.loc[missing_fair] = fair_model.predict(
            test_unsold.loc[missing_fair]
        ).to_numpy()
    test_unsold["price_position"] = (
        test_unsold["price_ask"].to_numpy(dtype=float) - test_fair.to_numpy(dtype=float)
    ) / test_fair.to_numpy(dtype=float)
    feature_pipeline = bundle["feature_pipeline"]
    model = bundle["model"]
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    result_rows = []

    for feature in EDITABLE_FEATURES:
        original, edited = _edit_one_feature(test_unsold, feature)
        if original.empty:
            result_rows.append(
                {
                    "feature": feature,
                    "eligible_cars": 0,
                    "model_mean_rmst_days_saved": None,
                    "model_mean_median_days_saved": None,
                    "true_mean_median_days_saved": None,
                    "true_mean_log_median_change": None,
                    "sign_agreement": None,
                    "near_zero_model_effect": None,
                    "wrong_sign": None,
                    "median_plateau_share": None,
                    "rmst_plateau_share": None,
                }
            )
            continue
        x = feature_pipeline.transform(original)
        x_edit = feature_pipeline.transform(edited)
        rmst_saved = days_saved(model, x, x_edit, method="rmst")
        median_saved = days_saved(model, x, x_edit, method="median")
        true_median, _ = _true_medians_and_survival(original, truth)
        true_median_edit, _ = _true_medians_and_survival(edited, truth)
        true_days_saved = true_median - true_median_edit
        true_log_change = np.log(true_median_edit) - np.log(true_median)
        mean_rmst = float(rmst_saved.mean())
        mean_median = float(median_saved.mean())
        mean_true = float(true_days_saved.mean())
        true_mean_log_change = float(true_log_change.mean())
        meaningful = abs(mean_true) > 1e-8
        sign_agreement = (
            bool(np.sign(mean_rmst) == np.sign(mean_true)) if meaningful else None
        )
        near_zero = abs(mean_rmst) < NEAR_ZERO_DAYS if meaningful else None
        wrong_sign = bool(np.sign(mean_rmst) != np.sign(mean_true)) if meaningful else None
        result_rows.append(
            {
                "feature": feature,
                "eligible_cars": int(len(original)),
                "model_mean_rmst_days_saved": mean_rmst,
                "model_mean_median_days_saved": mean_median,
                "true_mean_median_days_saved": mean_true,
                "true_mean_log_median_change": true_mean_log_change,
                "sign_agreement": sign_agreement,
                "near_zero_model_effect": near_zero,
                "wrong_sign": wrong_sign,
                "median_plateau_share": float((median_saved.abs() < PLATEAU_DAYS).mean()),
                "rmst_plateau_share": float((rmst_saved.abs() < PLATEAU_DAYS).mean()),
            }
        )

    result_table = pd.DataFrame(result_rows)
    nonzero_truth = result_table.loc[
        result_table["true_mean_median_days_saved"].abs() > 1e-8
    ]
    if len(nonzero_truth) >= 2:
        rank_correlation = spearmanr(
            nonzero_truth["model_mean_rmst_days_saved"],
            nonzero_truth["true_mean_median_days_saved"],
        )
        rho: float | None = float(rank_correlation.statistic)
        rho_p_value: float | None = float(rank_correlation.pvalue)
    else:
        rho = None
        rho_p_value = None
    eligible_counts = result_table["eligible_cars"].fillna(0).to_numpy(dtype=float)
    total_eligible = float(eligible_counts.sum())
    if total_eligible:
        median_plateau = float(
            np.nansum(
                result_table["median_plateau_share"].to_numpy(dtype=float)
                * eligible_counts
            )
            / total_eligible
        )
        rmst_plateau = float(
            np.nansum(
                result_table["rmst_plateau_share"].to_numpy(dtype=float)
                * eligible_counts
            )
            / total_eligible
        )
    else:
        raise ValueError("No editable counterfactuals were eligible.")
    stable_method = "rmst" if rmst_plateau <= median_plateau else "median"
    result = {
        "label": "Pre-Phase-4 counterfactual sanity check; diagnostic only",
        "data": "base synthetic held-out unsold rows",
        "production_model": DETECT_MODEL,
        "n_heldout_unsold": int(len(test_unsold)),
        "interventions": {
            "photo_count": "add up to 2 photos; ensure photo_count >= angle_coverage",
            "angle_coverage": "add 1 angle; increase photo_count if needed",
            "photo_quality_score": "add 0.1, capped at 1.0",
            "missing_specs_count": "remove 1 missing spec and add 8.5 completeness points",
            "has_inspection_report": "set false to true",
            "spec_completeness_pct": (
                "add up to 8.5 points and remove 1 missing spec when available"
            ),
            "price_ask": "held fixed",
            "price_position": "held fixed",
        },
        "true_effects": (
            "Counterfactual true median changes computed from the stored AFT "
            "coefficients; ground truth is evaluation-only."
        ),
        "near_zero_definition": f"absolute mean RMST days saved < {NEAR_ZERO_DAYS:g} day",
        "plateau_definition": f"absolute predicted days saved < {PLATEAU_DAYS:g} day",
        "plateau_share_over_all_eligible_edits": {
            "median": median_plateau,
            "rmst": rmst_plateau,
        },
        "days_saved_method": stable_method,
        "method_justification": (
            f"{stable_method.upper()} has the lower <1-day plateau share over eligible "
            "test edits; signed values are retained rather than clipped."
        ),
        "rank_correlation_rmst_model_vs_true_median_days_saved": {
            "rho": rho,
            "p_value": rho_p_value,
            "n_features": int(len(nonzero_truth)),
        },
        "features": result_rows,
        "wrong_sign_or_near_zero_features": result_table.loc[
            result_table["wrong_sign"].fillna(False)
            | result_table["near_zero_model_effect"].fillna(False),
            "feature",
        ].tolist(),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_counterfactuals(result_table, FIGURE_PATH)
    print(result_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"Weighted plateau shares (<1 day): median={median_plateau:.1%}, "
        f"RMST={rmst_plateau:.1%}; days_saved default={stable_method}."
    )
    print(
        f"Spearman(model RMST vs true median days saved)={rho!s} "
        f"over {len(nonzero_truth)} meaningful feature edits."
    )
    if result["wrong_sign_or_near_zero_features"]:
        print(
            "Model sign/near-zero warning for meaningful true effects: "
            + ", ".join(result["wrong_sign_or_near_zero_features"])
        )
    print(f"Saved: {OUTPUT_PATH}, {FIGURE_PATH}")
    return result


def _plot_counterfactuals(table: pd.DataFrame, destination: Path) -> None:
    import matplotlib.pyplot as plt

    rows = table.dropna(subset=["model_mean_rmst_days_saved"])
    positions = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(10, 5))
    width = 0.25
    axis.bar(
        positions - width,
        rows["model_mean_rmst_days_saved"],
        width,
        label="Model RMST days saved",
    )
    axis.bar(
        positions,
        rows["model_mean_median_days_saved"],
        width,
        label="Model median days saved",
    )
    axis.bar(
        positions + width,
        rows["true_mean_median_days_saved"],
        width,
        label="True AFT median days saved",
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(positions, rows["feature"], rotation=25, ha="right")
    axis.set_ylabel("Mean days saved; positive is faster")
    axis.set_title("Held-out unsold counterfactual sanity check")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    run_counterfactual_sanity()


if __name__ == "__main__":
    main()
