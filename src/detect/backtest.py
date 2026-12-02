"""Chronological backtest template with train-only feature and fair-value fitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator

from src.common.config import (
    PROJECT_ROOT,
    RANDOM_SEED,
    STALL_SURVIVAL_THRESHOLD,
)
from src.common.fair_value import FairValueModel, fit_fair_value
from src.common.schema import to_sksurv_y, validate_inventory_df
from src.common.true_model import true_median_days
from src.detect.features import FeaturePipeline

INVENTORY_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
TUNING_LOG_PATH = PROJECT_ROOT / "models" / "tuning_log.json"
RANDOM_TEST_PREDICTIONS_PATH = PROJECT_ROOT / "models" / "test_predictions.parquet"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
OOF_STALL_METRICS_PATH = PROJECT_ROOT / "models" / "oof_stall_metrics.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "temporal_backtest.json"
HORIZONS = np.asarray([30.0, 60.0, 90.0])


def _chronological_split(
    inventory: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if "list_date" not in inventory:
        raise ValueError("Temporal backtest requires list_date.")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be in [0.5, 1).")
    ordered = inventory.sort_values(["list_date", "vin_id"], kind="stable")
    split_index = int(np.floor(len(ordered) * train_fraction))
    cutoff = pd.Timestamp(ordered.iloc[split_index]["list_date"])
    train = ordered.loc[ordered["list_date"] < cutoff].copy()
    test = ordered.loc[ordered["list_date"] >= cutoff].copy()
    if train.empty or test.empty or train["list_date"].max() >= test["list_date"].min():
        raise ValueError("Chronological cutoff did not create disjoint cohorts.")
    return train, test, cutoff


def _calibration(
    predicted: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    *,
    horizons: np.ndarray = HORIZONS,
    bins: int = 10,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column, horizon in enumerate(horizons):
        prediction = predicted[:, column]
        labels = pd.qcut(
            pd.Series(prediction),
            q=min(bins, len(prediction)),
            duplicates="drop",
        )
        rows = []
        for label in labels.cat.categories:
            mask = labels == label
            if not bool(mask.any()):
                continue
            time, survival = kaplan_meier_estimator(
                events[mask.to_numpy()].astype(bool),
                durations[mask.to_numpy()].astype(float),
            )
            at_horizon = np.flatnonzero(time <= horizon)
            estimable = bool(float(durations[mask.to_numpy()].max()) >= horizon)
            observed = (
                float(survival[at_horizon[-1]]) if len(at_horizon) and estimable
                else 1.0 if estimable
                else None
            )
            rows.append(
                {
                    "n": int(mask.sum()),
                    "mean_predicted_survival": float(prediction[mask.to_numpy()].mean()),
                    "km_observed_survival": observed,
                    "estimable_at_horizon": estimable,
                }
            )
        result[f"day_{int(horizon)}"] = rows
    return result


def _survival_matrix(
    model: Any,
    features: pd.DataFrame,
    horizons: np.ndarray = HORIZONS,
) -> np.ndarray:
    functions = model.predict_survival_function(features)
    return np.vstack(
        [np.asarray(function(horizons), dtype=float) for function in functions]
    )


def _evaluate(
    model: Any,
    features: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
) -> dict[str, Any]:
    matrix = _survival_matrix(model, features)
    train_times = y_train["days_on_lot"]
    test_times = y_test["days_on_lot"]
    ibs_lower = max(float(train_times.min()), float(test_times.min()), 30.0) + 1e-6
    ibs_upper = min(float(train_times.max()), float(test_times.max()), 90.0) - 1e-6
    if ibs_lower >= ibs_upper:
        raise ValueError(
            "Temporal cohorts do not have a supported follow-up interval for IBS."
        )
    ibs_times = np.linspace(ibs_lower, ibs_upper, 50)
    ibs_matrix = _survival_matrix(model, features, ibs_times)
    risk = np.asarray(model.predict(features), dtype=float)
    c_index = concordance_index_ipcw(
        y_train,
        y_test,
        risk,
        tau=float(test_times.max()) - 1e-6,
    )[0]
    auc_horizons = np.asarray(
        [horizon for horizon in HORIZONS if horizon < float(test_times.max())],
        dtype=float,
    )
    auc_values, mean_auc = cumulative_dynamic_auc(
        y_train, y_test, risk, auc_horizons
    )
    auc_by_horizon = {
        int(horizon): float(value)
        for horizon, value in zip(auc_horizons, auc_values, strict=True)
    }
    ibs = integrated_brier_score(y_train, y_test, ibs_matrix, ibs_times)
    result = {
        "ipcw_c_index": float(c_index),
        "integrated_brier_score": float(ibs),
        "ibs_time_range_days": [float(ibs_times[0]), float(ibs_times[-1])],
        "auc_30": auc_by_horizon.get(30),
        "auc_60": auc_by_horizon.get(60),
        "auc_90": auc_by_horizon.get(90),
        "auc_90_status": (
            "estimable"
            if auc_by_horizon.get(90) is not None
            else f"not estimable; test follow-up ends at {test_times.max():.1f} days"
        ),
        "mean_dynamic_auc": float(mean_auc),
        "calibration_deciles": _calibration(matrix, durations, events),
    }
    return result


def _stall_classification(
    model: RandomSurvivalForest,
    features: pd.DataFrame,
    later_unsold: pd.DataFrame,
    truth: dict[str, Any],
) -> dict[str, float | int]:
    functions = model.predict_survival_function(features)
    times = np.asarray(model.unique_times_, dtype=float)
    ages = later_unsold["days_on_lot"].to_numpy(dtype=float)
    predicted_survival = np.asarray(
        [
            float(function(np.clip(age, times[0], times[-1])))
            for function, age in zip(functions, ages, strict=True)
        ],
        dtype=float,
    )
    median = true_median_days(later_unsold, truth).to_numpy(dtype=float)
    shape = float(truth["time_to_sell_model"]["weibull_shape"])
    true_survival = np.exp(-np.log(2.0) * (ages / median) ** shape)
    predicted = predicted_survival < STALL_SURVIVAL_THRESHOLD
    actual = true_survival < STALL_SURVIVAL_THRESHOLD
    true_positive = int(np.sum(predicted & actual))
    precision = true_positive / int(predicted.sum()) if predicted.any() else 0.0
    recall = true_positive / int(actual.sum()) if actual.any() else 0.0
    return {
        "n_later_unsold": int(len(later_unsold)),
        "n_flagged": int(predicted.sum()),
        "flag_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "precision_vs_synthetic_label": float(precision),
        "recall_vs_synthetic_label": float(recall),
        "synthetic_truth_used_for_posthoc_label_only": 1,
    }


def _random_split_calibration() -> dict[str, Any]:
    inventory = pd.read_parquet(INVENTORY_PATH)
    predictions = pd.read_parquet(RANDOM_TEST_PREDICTIONS_PATH)
    metrics: dict[str, Any] = {}
    for model_name, model_predictions in predictions.groupby("model", sort=True):
        if model_name not in {"tuned_rsf", "tuned_cox"}:
            continue
        joined = model_predictions.merge(
            inventory[["vin_id", "days_on_lot"]],
            on="vin_id",
            how="left",
            validate="one_to_one",
        )
        probability_columns = [f"S_hat_{day}" for day in (30, 60, 90)]
        matrix = joined[probability_columns].to_numpy(dtype=float)
        metrics[model_name] = _calibration(
            matrix,
            joined["days_on_lot"].to_numpy(dtype=float),
            joined["sold"].to_numpy(dtype=bool),
        )
    return metrics


def run_temporal_backtest(
    inventory_path: Path = INVENTORY_PATH,
    *,
    truth_path: Path = TRUTH_PATH,
    seed: int = RANDOM_SEED,
    train_fraction: float = 0.70,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    inventory = pd.read_parquet(inventory_path)
    validate_inventory_df(inventory)
    train, test, cutoff = _chronological_split(
        inventory,
        train_fraction=train_fraction,
    )
    if not TUNING_LOG_PATH.is_file():
        raise FileNotFoundError(f"Selected model config missing: {TUNING_LOG_PATH}")
    selected = json.loads(TUNING_LOG_PATH.read_text(encoding="utf-8"))
    if selected.get("smoke_only"):
        raise ValueError("A --fast tuning selection cannot be used for headline backtests.")
    configuration = selected["best_rsf"]["config"]
    fair_model: FairValueModel = fit_fair_value(
        train,
        seed=seed,
        n_estimators=220,
    )
    train_fair = fair_model.oof_predict(train).to_numpy(dtype=float)
    test_fair = fair_model.predict(test).to_numpy(dtype=float)
    train_features = train.copy()
    test_features = test.copy()
    train_features["price_fair_hat"] = train_fair
    test_features["price_fair_hat"] = test_fair
    train_features["price_position"] = (
        train_features["price_ask"].to_numpy(dtype=float) - train_fair
    ) / train_fair
    test_features["price_position"] = (
        test_features["price_ask"].to_numpy(dtype=float) - test_fair
    ) / test_fair

    rsf_pipeline = FeaturePipeline(encoding=configuration["encoding"])
    x_train_rsf = rsf_pipeline.fit_transform(train_features)
    x_test_rsf = rsf_pipeline.transform(test_features)
    rsf = RandomSurvivalForest(
        n_estimators=int(configuration["n_estimators"]),
        min_samples_leaf=int(configuration["min_samples_leaf"]),
        min_samples_split=int(configuration["min_samples_split"]),
        max_features=configuration["max_features"],
        max_depth=configuration["max_depth"],
        n_jobs=-1,
        random_state=seed,
    )
    y_train = to_sksurv_y(train)
    y_test = to_sksurv_y(test)
    rsf.fit(x_train_rsf, y_train)

    cox_pipeline = FeaturePipeline(encoding="onehot", scale_numeric=True)
    x_train_cox = cox_pipeline.fit_transform(train_features)
    x_test_cox = cox_pipeline.transform(test_features)
    cox = CoxPHSurvivalAnalysis(
        alpha=float(selected["best_cox"]["alpha"]),
        n_iter=100,
    )
    cox.fit(x_train_cox, y_train)

    durations = test["days_on_lot"].to_numpy(dtype=float)
    events = test["sold"].to_numpy(dtype=bool)
    rsf_metrics = _evaluate(
        rsf, x_test_rsf, y_train, y_test, durations, events
    )
    cox_metrics = _evaluate(
        cox, x_test_cox, y_train, y_test, durations, events
    )
    unsold_mask = ~test["sold"].astype(bool)
    stall_metrics = _stall_classification(
        rsf,
        x_test_rsf.loc[unsold_mask.to_numpy()],
        test.loc[unsold_mask],
        json.loads(truth_path.read_text(encoding="utf-8")),
    )
    random_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    random_stall = json.loads(OOF_STALL_METRICS_PATH.read_text(encoding="utf-8"))
    random_calibration = _random_split_calibration()
    comparison: dict[str, Any] = {}
    for model_key, temporal in (("RSF", rsf_metrics), ("CoxPH", cox_metrics)):
        random = random_metrics["models"][model_key]
        comparison[model_key] = {
            key: {
                "random_split": float(random[source]),
                "temporal": (
                    float(temporal[key]) if temporal[key] is not None else None
                ),
                "temporal_minus_random": (
                    float(temporal[key] - random[source])
                    if temporal[key] is not None
                    else None
                ),
            }
            for key, source in (
                ("ipcw_c_index", "c_index_ipcw"),
                ("integrated_brier_score", "integrated_brier_score"),
                ("auc_30", "auc_30"),
                ("auc_60", "auc_60"),
                ("auc_90", "auc_90"),
            )
        }
    comparison["stall_flags"] = {
        "random_oof_precision": float(random_stall["precision"]),
        "temporal_precision": float(stall_metrics["precision_vs_synthetic_label"]),
        "random_oof_recall": float(random_stall["recall"]),
        "temporal_recall": float(stall_metrics["recall_vs_synthetic_label"]),
        "note": "The random comparator is overall OOF; temporal is the later cohort.",
    }
    result: dict[str, Any] = {
        "synthetic_data_only": True,
        "split": {
            "method": "list_date chronological split",
            "training_fraction_requested": train_fraction,
            "cutoff_exclusive_for_training": cutoff.isoformat(),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_max_list_date": train["list_date"].max().isoformat(),
            "test_min_list_date": test["list_date"].min().isoformat(),
            "same_snapshot_censoring_applied": True,
        },
        "models": {"RSF": rsf_metrics, "CoxPH": cox_metrics},
        "stall_flags": stall_metrics,
        "random_split_calibration_deciles": random_calibration,
        "comparison_with_random_split": comparison,
        "fit_isolation": {
            "fair_value_fit_rows": int(len(train)),
            "feature_encoder_fit_rows": int(len(train)),
            "test_rows_used_for_fitting": False,
        },
        "note": (
            "Synthetic chronological backtest template; still-unsold vehicles are "
            "right-censored at the shared snapshot date. Truth is used only to "
            "create the post-hoc stall-label comparison."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


def main() -> None:
    result = run_temporal_backtest()
    print(f"Saved chronological backtest to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
