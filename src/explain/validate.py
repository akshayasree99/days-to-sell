"""Compare grouped explanations with synthetic truth and the Cox cross-check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import PROJECT_ROOT
from src.common.true_model import true_median_days
from src.detect.crossfit import (
    CROSSFIT_FEATURES_PATH,
    FOLDS_PATH,
    CrossFittedRSF,
)
from src.explain.attribution import (
    GROUPS,
    build_hybrid,
    exact_group_shapley,
    group_attribution_for_estimator,
)
from src.explain.run import EXPLANATIONS_JSON_PATH, INVENTORY_PATH

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "explanation_validation.json"
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
ATTRIBUTION_FIGURE_PATH = FIGURE_DIR / "attribution_validation.png"
BUCKET_MIX_FIGURE_PATH = FIGURE_DIR / "bucket_mix.png"


def _true_position(row: pd.Series, truth: dict[str, Any]) -> float:
    fair_by_vin = truth["fair_price_model"]["price_fair_true_by_vin"]
    vin = str(row["vin_id"])
    if vin not in fair_by_vin:
        raise ValueError(f"No true fair price exists for peer VIN {vin}.")
    fair = float(fair_by_vin[vin])
    return (float(row["price_ask"]) - fair) / fair


def true_group_attribution(
    stalled_car: pd.Series,
    reference_car: pd.Series,
    truth: dict[str, Any],
) -> dict[str, float]:
    """Attribute true Weibull medians using each source car's true price position."""
    x_price = _true_position(stalled_car, truth)
    ref_price = _true_position(reference_car, truth)
    coalition_rows = []
    true_prices = []
    for mask in range(1 << len(GROUPS)):
        from_stalled = frozenset(
            group for index, group in enumerate(GROUPS)
            if mask & (1 << index)
        )
        coalition_rows.append(
            build_hybrid(stalled_car, reference_car, from_stalled)
        )
        true_prices.append(x_price if "price" in from_stalled else ref_price)
    frame = pd.DataFrame(coalition_rows)
    medians = true_median_days(
        frame,
        truth,
        true_price_positions=np.asarray(true_prices, dtype=float),
    )
    coalition_values = {
        mask: float(value)
        for mask, value in enumerate(medians.to_numpy(dtype=float))
    }
    attributions, error = exact_group_shapley(
        lambda mask: coalition_values[mask], groups=GROUPS
    )
    if error >= 1e-6:
        raise ArithmeticError(
            f"True-function Shapley additivity failed: {error:.3g} days."
        )
    return attributions


def _spearman(values_left: np.ndarray, values_right: np.ndarray) -> float | None:
    if len(values_left) < 2 or np.ptp(values_left) == 0 or np.ptp(values_right) == 0:
        return None
    statistic = spearmanr(values_left, values_right).statistic
    return float(statistic) if np.isfinite(statistic) else None


def _sign_agreement(values_left: np.ndarray, values_right: np.ndarray) -> float | None:
    meaningful = np.abs(values_right) > 1e-10
    if not meaningful.any():
        return None
    return float(
        (
            np.sign(values_left[meaningful])
            == np.sign(values_right[meaningful])
        ).mean()
    )


def _bucket_share(values: dict[str, np.ndarray], bucket: str) -> float:
    total = sum(float(np.abs(values[name]).sum()) for name in GROUPS)
    return float(np.abs(values[bucket]).sum() / total) if total > 0 else 0.0


def _top_bucket_shares(values: dict[str, np.ndarray]) -> dict[str, float]:
    if not len(values[GROUPS[0]]):
        return {name: 0.0 for name in GROUPS}
    top = [
        max(GROUPS, key=lambda bucket: abs(values[bucket][row]))
        for row in range(len(values[GROUPS[0]]))
    ]
    return {bucket: float(np.mean(np.asarray(top) == bucket)) for bucket in GROUPS}


def _comparison_metrics(
    reference_values: dict[str, np.ndarray],
    candidate_values: dict[str, np.ndarray],
) -> dict[str, Any]:
    bucket_stats: dict[str, Any] = {}
    for bucket in GROUPS:
        ref = reference_values[bucket]
        candidate = candidate_values[bucket]
        magnitude_ratio = (
            float(np.abs(candidate).sum() / np.abs(ref).sum())
            if np.abs(ref).sum() > 0
            else None
        )
        bucket_stats[bucket] = {
            "sign_agreement": _sign_agreement(candidate, ref),
            "spearman": _spearman(candidate, ref),
            "magnitude_ratio_candidate_to_reference": magnitude_ratio,
        }
    candidate_top = np.array(
        [
            max(GROUPS, key=lambda bucket: abs(candidate_values[bucket][row]))
            for row in range(len(candidate_values[GROUPS[0]]))
        ]
    )
    reference_top = np.array(
        [
            max(GROUPS, key=lambda bucket: abs(reference_values[bucket][row]))
            for row in range(len(reference_values[GROUPS[0]]))
        ]
    )
    top_agreement = (
        float(np.mean(candidate_top == reference_top))
        if len(candidate_top)
        else None
    )
    return {
        "by_bucket": bucket_stats,
        "top_bucket_agreement": top_agreement,
        "candidate_price_top_share": float(np.mean(candidate_top == "price"))
        if len(candidate_top)
        else None,
        "reference_price_top_share": float(np.mean(reference_top == "price"))
        if len(reference_top)
        else None,
    }


def _make_figures(
    comparison_frame: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, bucket in zip(axes.flat, GROUPS, strict=True):
        x = comparison_frame[f"true_{bucket}"].to_numpy(dtype=float)
        y = comparison_frame[f"rsf_{bucket}"].to_numpy(dtype=float)
        axis.scatter(x, y, s=14, alpha=0.55)
        extent = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), 1.0)
        axis.plot([-extent, extent], [-extent, extent], "--", color="gray", linewidth=1)
        axis.set_title(bucket.title())
        axis.set_xlabel("True AFT Shapley (days)")
        axis.set_ylabel("OOF RSF Shapley (days)")
        axis.grid(alpha=0.2)
    fig.suptitle("Cross-fitted RSF attribution versus synthetic truth")
    fig.tight_layout()
    fig.savefig(ATTRIBUTION_FIGURE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    model_names = ("RSF", "True AFT", "Cox")
    share_keys = ("rsf", "true", "cox")
    shares = summary["aggregate_bucket_shares"]
    bottom = np.zeros(len(model_names), dtype=float)
    fig, axis = plt.subplots(figsize=(8, 5))
    for bucket in GROUPS:
        heights = np.array([shares[key][bucket] for key in share_keys], dtype=float)
        axis.bar(model_names, heights, bottom=bottom, label=bucket.title())
        bottom += heights
    axis.set_ylim(0, 1)
    axis.set_ylabel("Share of absolute attributed days")
    axis.set_title("Mean absolute attribution mix for OOF-stalled cars")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(BUCKET_MIX_FIGURE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_validation(
    explanations_path: Path = EXPLANATIONS_JSON_PATH,
    inventory_path: Path = INVENTORY_PATH,
    feature_predictions_path: Path = CROSSFIT_FEATURES_PATH,
    truth_path: Path = TRUTH_PATH,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    """Validate all available peer contrasts against truth and fold-matched Cox."""
    explanations = json.loads(explanations_path.read_text(encoding="utf-8"))
    inventory = pd.read_parquet(inventory_path)
    predictions = pd.read_parquet(feature_predictions_path)
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    crossfit = CrossFittedRSF.load(folds_path=FOLDS_PATH)
    prepared = inventory.merge(
        predictions,
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    by_vin = prepared.set_index(prepared["vin_id"].astype(str), drop=False)
    car_records: list[dict[str, Any]] = []
    for explanation in explanations:
        if not explanation.get("explanation_available"):
            continue
        stalled = by_vin.loc[str(explanation["vin_id"])]
        rsf_by_peer = {item["vin_id"]: item for item in explanation["peers"]}
        true_peers = []
        cox_peers = []
        for peer_id in rsf_by_peer:
            peer = by_vin.loc[str(peer_id)]
            true_peers.append(true_group_attribution(stalled, peer, truth))
            cox_phi, _, _, _, _ = group_attribution_for_estimator(
                stalled,
                peer,
                crossfit,
                estimator="cox",
            )
            cox_peers.append(cox_phi)
        record: dict[str, Any] = {"vin_id": str(explanation["vin_id"])}
        for bucket in GROUPS:
            record[f"rsf_{bucket}"] = float(
                np.mean(
                    [item["group_phi"][bucket] for item in rsf_by_peer.values()]
                )
            )
            record[f"true_{bucket}"] = float(
                np.mean([item[bucket] for item in true_peers])
            )
            record[f"cox_{bucket}"] = float(
                np.mean([item[bucket] for item in cox_peers])
            )
        car_records.append(record)
    if not car_records:
        raise ValueError("No complete peer explanations are available for validation.")
    comparison_frame = pd.DataFrame(car_records)

    values = {
        estimator: {
            bucket: comparison_frame[f"{estimator}_{bucket}"].to_numpy(dtype=float)
            for bucket in GROUPS
        }
        for estimator in ("rsf", "true", "cox")
    }
    means = {
        estimator: {
            bucket: float(values[estimator][bucket].mean())
            for bucket in GROUPS
        }
        for estimator in ("rsf", "true", "cox")
    }
    aggregate_shares = {
        estimator: {
            bucket: _bucket_share(values[estimator], bucket)
            for bucket in GROUPS
        }
        for estimator in ("rsf", "true", "cox")
    }
    top_bucket_shares = {
        estimator: _top_bucket_shares(values[estimator])
        for estimator in ("rsf", "true", "cox")
    }
    summary: dict[str, Any] = {
        "n_explanations": int(len(comparison_frame)),
        "attribution_share_definition": (
            "Absolute bucket contributions pooled across explained cars; shares sum to 1."
        ),
        "aggregate_mean_phi_days": means,
        "aggregate_bucket_shares": aggregate_shares,
        "top_bucket_shares": top_bucket_shares,
        "rsf_vs_true": _comparison_metrics(values["true"], values["rsf"]),
        "rsf_vs_cox": _comparison_metrics(values["cox"], values["rsf"]),
        "price_top_share": {
            "rsf": top_bucket_shares["rsf"]["price"],
            "true": top_bucket_shares["true"]["price"],
            "cox": top_bucket_shares["cox"]["price"],
        },
        "price_share_of_absolute_attribution": {
            estimator: aggregate_shares[estimator]["price"]
            for estimator in ("rsf", "true", "cox")
        },
        "validation_rows": car_records,
        "note": (
            "Ground truth is used only for post-hoc validation. Cox uses the same "
            "cross-fit folds and the previously selected alpha; no model is tuned here."
        ),
    }
    summary["aggregate_bucket_table"] = [
        {
            "bucket": bucket,
            "rsf_mean_phi_days": means["rsf"][bucket],
            "true_mean_phi_days": means["true"][bucket],
            "cox_mean_phi_days": means["cox"][bucket],
            "rsf_absolute_share": aggregate_shares["rsf"][bucket],
            "true_absolute_share": aggregate_shares["true"][bucket],
            "cox_absolute_share": aggregate_shares["cox"][bucket],
            "rsf_true_sign_agreement": summary["rsf_vs_true"]["by_bucket"][bucket][
                "sign_agreement"
            ],
            "rsf_true_spearman": summary["rsf_vs_true"]["by_bucket"][bucket]["spearman"],
            "rsf_true_magnitude_ratio": summary["rsf_vs_true"]["by_bucket"][bucket][
                "magnitude_ratio_candidate_to_reference"
            ],
            "rsf_cox_sign_agreement": summary["rsf_vs_cox"]["by_bucket"][bucket][
                "sign_agreement"
            ],
            "rsf_cox_spearman": summary["rsf_vs_cox"]["by_bucket"][bucket]["spearman"],
            "rsf_cox_magnitude_ratio": summary["rsf_vs_cox"]["by_bucket"][bucket][
                "magnitude_ratio_candidate_to_reference"
            ],
        }
        for bucket in GROUPS
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _make_figures(comparison_frame, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "validation_rows"}, indent=2))
    print(f"Saved: {output_path}, {ATTRIBUTION_FIGURE_PATH}, {BUCKET_MIX_FIGURE_PATH}")
    return summary


def main() -> None:
    run_validation()


if __name__ == "__main__":
    main()
