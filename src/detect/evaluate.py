"""Evaluate stall flags and calibration against the synthetic truth only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sksurv.nonparametric import kaplan_meier_estimator

from src.common.config import PROJECT_ROOT, STALL_SURVIVAL_THRESHOLD
from src.common.fair_value import FairValueModel
from src.common.schema import validate_inventory_df
from src.common.true_model import true_median_days
from src.detect.stall import (
    STALL_FLAGS_PATH,
    _functions_on_grid,
    detect_stalls,
    survival_at,
)
from src.detect.train import (
    DATA_PATH,
    METRICS_PATH,
    RSF_PATH,
    split_inventory,
)

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
CALIBRATION_PATH = FIGURE_DIR / "calibration.png"
SURVIVAL_EXAMPLES_PATH = FIGURE_DIR / "survival_examples.png"
CALIBRATION_HORIZONS = np.array([30.0, 60.0, 90.0])


def _km_at_horizon(frame: pd.DataFrame, horizon: float) -> float:
    event_times, survival = kaplan_meier_estimator(
        frame["sold"].to_numpy(dtype=bool),
        frame["days_on_lot"].to_numpy(dtype=float),
    )
    index = np.searchsorted(event_times, horizon, side="right") - 1
    return 1.0 if index < 0 else float(survival[index])


def _calibration_rows(
    test_df: pd.DataFrame, predicted_survival: np.ndarray
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for column, horizon in enumerate(CALIBRATION_HORIZONS):
        prediction = predicted_survival[:, column]
        bins = pd.qcut(
            pd.Series(prediction, index=test_df.index),
            q=10,
            labels=False,
            duplicates="drop",
        )
        for bin_id in sorted(bins.dropna().unique()):
            members = bins.index[bins == bin_id]
            group = test_df.loc[members]
            rows.append(
                {
                    "horizon_days": int(horizon),
                    "decile": int(bin_id) + 1,
                    "n": int(len(group)),
                    "predicted_survival": float(prediction[test_df.index.get_indexer(members)].mean()),
                    "observed_km_survival": _km_at_horizon(group, horizon),
                }
            )
    return pd.DataFrame(rows)


def _true_medians_and_survival(
    unsold: pd.DataFrame, truth: dict[str, Any]
) -> tuple[pd.Series, pd.Series]:
    true_median = true_median_days(unsold, truth)
    model = truth["time_to_sell_model"]
    shape = float(model["weibull_shape"])
    true_survival_at_age = np.exp(
        -np.log(2.0)
        * (unsold["days_on_lot"].to_numpy(dtype=float) / true_median.to_numpy()) ** shape
    )
    return true_median, pd.Series(
        true_survival_at_age,
        index=unsold.index,
        name="true_survival_at_age",
    )


def _prepare_for_rsf(
    frame: pd.DataFrame,
    bundle: dict[str, Any],
    fair_model: FairValueModel,
) -> pd.DataFrame:
    result = frame.copy()
    if "price_position" not in result:
        known = bundle.get("fair_values_by_vin", {})
        values = result["vin_id"].astype(str).map(known).astype(float)
        missing = values.isna()
        if missing.any():
            values.loc[missing] = fair_model.predict(result.loc[missing]).to_numpy()
        if (values <= 0).any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError("Fair-value predictions must be finite and positive.")
        result["price_position"] = (
            result["price_ask"].to_numpy(dtype=float) - values.to_numpy(dtype=float)
        ) / values.to_numpy(dtype=float)
    return result


def _plot_calibration(calibration: pd.DataFrame, destination: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(CALIBRATION_HORIZONS), figsize=(13, 4), sharex=True, sharey=True)
    for axis, horizon in zip(axes, CALIBRATION_HORIZONS, strict=True):
        rows = calibration.loc[calibration["horizon_days"] == horizon]
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        axis.scatter(
            rows["predicted_survival"],
            rows["observed_km_survival"],
            s=28,
            alpha=0.8,
        )
        axis.set_title(f"{int(horizon)} days")
        axis.set_xlabel("Mean predicted survival")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Observed Kaplan–Meier survival")
    fig.suptitle("RSF calibration on held-out inventory")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_survival_examples(
    flags: pd.DataFrame,
    inventory: pd.DataFrame,
    bundle: dict[str, Any],
    fair_model: FairValueModel,
    destination: Path,
) -> None:
    import matplotlib.pyplot as plt

    unsold_flags = flags.merge(
        inventory.loc[~inventory["sold"], ["vin_id", "days_on_lot"]],
        on="vin_id",
        how="inner",
        validate="one_to_one",
    )
    stalled = unsold_flags.loc[unsold_flags["stalled"]].sort_values("S_hat_age").head(3)
    healthy = (
        unsold_flags.loc[~unsold_flags["stalled"]]
        .sort_values("S_hat_age", ascending=False)
        .head(3)
    )
    selected = pd.concat([stalled, healthy], ignore_index=True)
    if selected.empty:
        raise ValueError("No unsold rows available for survival example plotting.")
    frame = inventory.set_index("vin_id").loc[selected["vin_id"]].reset_index()
    frame = _prepare_for_rsf(frame, bundle, fair_model)
    features = bundle["feature_pipeline"].transform(frame)
    times, survival = _functions_on_grid(bundle["model"], features)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    groups = [stalled, healthy]
    titles = ["Stalled examples", "Not flagged examples"]
    lookup = {str(vin): index for index, vin in enumerate(frame["vin_id"].astype(str))}
    for axis, group, title in zip(axes, groups, titles, strict=True):
        for _, row in group.iterrows():
            row_index = lookup[str(row["vin_id"])]
            axis.step(times, survival[row_index], where="post", label=str(row["vin_id"]))
            axis.axvline(float(row["age"]), color="gray", alpha=0.2, linewidth=0.8)
            age_idx = np.searchsorted(times, float(row["age"]), side="right") - 1
            age_survival = survival[row_index, max(age_idx, 0)]
            axis.scatter([row["age"]], [age_survival], s=18)
        axis.set_title(title)
        axis.set_xlabel("Days on lot")
        axis.grid(alpha=0.2)
        if len(group):
            axis.legend(fontsize=7)
    axes[0].set_ylabel("Predicted survival probability")
    fig.suptitle("Predicted survival curves; vertical marks show current age")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    data_path: Path = DATA_PATH,
    truth_path: Path = TRUTH_PATH,
    metrics_path: Path = METRICS_PATH,
    rsf_path: Path = RSF_PATH,
    flags_path: Path = STALL_FLAGS_PATH,
) -> dict[str, Any]:
    """Evaluate the saved detector, calibration, and synthetic truth diagnostics."""
    inventory = pd.read_parquet(data_path)
    validate_inventory_df(inventory)
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = joblib.load(rsf_path)
    fair_model = FairValueModel.load()
    if not flags_path.is_file():
        flags = detect_stalls(inventory, bundle, fair_model, flags_path)
    else:
        flags = pd.read_parquet(flags_path)

    unsold = inventory.loc[~inventory["sold"]].copy()
    merged = unsold.merge(flags, on="vin_id", how="left", validate="one_to_one")
    if merged["stalled"].isna().any():
        raise ValueError("Stall flags do not cover every currently-unsold VIN.")
    true_median, true_survival = _true_medians_and_survival(unsold, truth)
    actual_labels = true_survival < STALL_SURVIVAL_THRESHOLD
    predicted_labels = merged.set_index("vin_id").loc[unsold["vin_id"], "stalled"].to_numpy(dtype=bool)
    true_labels = actual_labels.to_numpy(dtype=bool)
    true_positive = int(np.sum(predicted_labels & true_labels))
    precision = true_positive / int(predicted_labels.sum()) if predicted_labels.any() else 0.0
    recall = true_positive / int(true_labels.sum()) if true_labels.any() else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    flag_count = int(predicted_labels.sum())
    flag_rate = flag_count / len(unsold) if len(unsold) else 0.0
    rate_out_of_band = not 0.05 <= flag_rate <= 0.40
    median_age = float(unsold["days_on_lot"].median()) if len(unsold) else 0.0
    median_survival_at_age = (
        float(merged["S_hat_age"].median()) if len(merged) else 0.0
    )
    unflagged = merged.loc[~merged["stalled"].astype(bool)]
    unflagged_median_age = (
        float(unflagged["age"].median()) if len(unflagged) else 0.0
    )
    unflagged_median_t_hat = (
        float(unflagged["T_hat"].median()) if len(unflagged) else 0.0
    )
    if rate_out_of_band:
        flag_rate_note = (
            f"Outside the requested 5–40% diagnostic band. The 0.25 survival cutoff "
            f"was applied unchanged. Only {flag_rate:.1%} have predicted survival "
            f"below {STALL_SURVIVAL_THRESHOLD:.2f} at current age; the median predicted survival at age is "
            f"{median_survival_at_age:.3f}. Unflagged cars have median age "
            f"{unflagged_median_age:.1f} days and median predicted sale time "
            f"{unflagged_median_t_hat:.1f} days, so most have not crossed the "
            "configured survival threshold. This is a threshold/distribution diagnostic, "
            "not a tuned target."
        )
    else:
        flag_rate_note = (
            f"Within the requested 5–40% diagnostic band at the fixed 0.25 survival "
            f"cutoff; unsold median age is {median_age:.1f} days."
        )

    _, test_df = split_inventory(inventory)
    test_with_position = _prepare_for_rsf(test_df, bundle, fair_model)
    test_features = bundle["feature_pipeline"].transform(test_with_position)
    predicted_test_survival = survival_at(
        bundle["model"], test_features, CALIBRATION_HORIZONS
    )
    calibration = _calibration_rows(test_df, predicted_test_survival)
    calibration["absolute_error"] = (
        calibration["predicted_survival"] - calibration["observed_km_survival"]
    ).abs()
    calibration_mae = float(calibration["absolute_error"].mean())
    _plot_calibration(calibration, CALIBRATION_PATH)
    _plot_survival_examples(
        flags,
        inventory,
        bundle,
        fair_model,
        SURVIVAL_EXAMPLES_PATH,
    )

    predicted_t = merged["T_hat"].to_numpy(dtype=float)
    spearman = spearmanr(predicted_t, true_median.to_numpy(dtype=float))
    evaluation = {
        "unsold_count": int(len(unsold)),
        "flagged_count": flag_count,
        "flagged_rate": float(flag_rate),
        "flag_rate_outside_5_40_percent": bool(rate_out_of_band),
        "flag_rate_note": flag_rate_note,
        "median_predicted_survival_at_current_age": median_survival_at_age,
        "unflagged_median_age_days": unflagged_median_age,
        "unflagged_median_predicted_sale_time_days": unflagged_median_t_hat,
        "stall_classification_vs_true_synthetic_label": {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "true_positive": true_positive,
            "predicted_positive": flag_count,
            "actual_positive": int(true_labels.sum()),
        },
        "predicted_T_hat_vs_true_median_spearman": {
            "rho": float(spearman.statistic),
            "p_value": float(spearman.pvalue),
            "n": int(len(unsold)),
        },
        "heldout_calibration": {
            "horizons_days": CALIBRATION_HORIZONS.astype(int).tolist(),
            "decile_rows": int(len(calibration)),
            "mean_absolute_calibration_error": calibration_mae,
            "table": calibration.drop(columns="absolute_error").to_dict(orient="records"),
        },
        "figures": {
            "calibration": str(CALIBRATION_PATH.relative_to(PROJECT_ROOT)),
            "survival_examples": str(SURVIVAL_EXAMPLES_PATH.relative_to(PROJECT_ROOT)),
        },
    }
    metrics["synthetic_ground_truth_evaluation"] = evaluation
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"Stall flags: {flag_count}/{len(unsold)} unsold "
        f"({flag_rate:.1%}); precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}"
    )
    print(
        "Spearman(T_hat, true median)="
        f"{spearman.statistic:.4f} (p={spearman.pvalue:.3g}, n={len(unsold)})"
    )
    print(
        f"Held-out calibration MAE={calibration_mae:.4f} "
        f"across {len(calibration)} horizon/decile groups"
    )
    print(flag_rate_note)
    print(f"Saved figures: {CALIBRATION_PATH}, {SURVIVAL_EXAMPLES_PATH}")
    print(f"Updated metrics: {metrics_path}")
    return evaluation


def main() -> None:
    run_evaluation()


if __name__ == "__main__":
    main()
