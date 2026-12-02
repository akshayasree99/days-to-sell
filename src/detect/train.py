"""Fit the Phase 2 survival models and save evaluation-ready artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator

from src.common.config import PROJECT_ROOT, RANDOM_SEED, T_NORMAL_DAYS
from src.common.fair_value import FairValueModel, fit_fair_value
from src.common.schema import to_sksurv_y, validate_inventory_df
from src.detect.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FeaturePipeline

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
METRICS_PATH = MODEL_DIR / "metrics.json"
RSF_PATH = MODEL_DIR / "rsf.joblib"
FAIR_VALUE_PATH = MODEL_DIR / "fair_value.joblib"
RSF_BASELINE_PATH = MODEL_DIR / "rsf_old.joblib"
EVALUATION_TIMES = np.array([30.0, 60.0, 90.0])


def split_inventory(
    df: pd.DataFrame, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the fixed 80/20 split stratified by observed sale status."""
    train_rows, test_rows = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        random_state=seed,
        stratify=df["sold"].to_numpy(dtype=bool),
    )
    return df.iloc[train_rows].copy(), df.iloc[test_rows].copy()


def _survival_matrix(model: Any, matrix: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    functions = model.predict_survival_function(matrix)
    return np.vstack([np.asarray(function(times), dtype=float) for function in functions])


def _km_curve(y_train: np.ndarray, times: np.ndarray) -> np.ndarray:
    event_times, survival = kaplan_meier_estimator(
        y_train["sold"], y_train["days_on_lot"]
    )
    indexes = np.searchsorted(event_times, times, side="right") - 1
    return np.where(indexes < 0, 1.0, survival[np.maximum(indexes, 0)])


def _ibs_grid(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    train_times = y_train["days_on_lot"]
    test_times = y_test["days_on_lot"]
    lower = max(float(train_times.min()), float(test_times.min()), 30.0) + 1e-6
    upper = min(float(train_times.max()), float(test_times.max())) - 1e-6
    if lower >= upper:
        raise ValueError(
            "Train/test follow-up ranges do not support an interior IBS time grid."
        )
    return np.linspace(lower, upper, 50)


def _cox_pipeline() -> Pipeline:
    numeric_features = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL_FEATURES]
    preprocessing = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_FEATURES),
            ),
            ("numeric", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("cox", CoxPHSurvivalAnalysis(alpha=0.01, n_iter=100)),
        ]
    )


def _metric_row(
    model: Any,
    test_features: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    ibs_times: np.ndarray,
    km_survival: np.ndarray | None = None,
) -> dict[str, float]:
    risk = (
        np.zeros(len(test_features), dtype=float)
        if km_survival is not None
        else np.asarray(model.predict(test_features), dtype=float)
    )
    survival_ibs = (
        np.tile(km_survival, (len(test_features), 1))
        if km_survival is not None
        else _survival_matrix(model, test_features, ibs_times)
    )
    aucs, _ = cumulative_dynamic_auc(
        y_train,
        y_test,
        risk,
        EVALUATION_TIMES,
    )
    ipcw_cindex = concordance_index_ipcw(y_train, y_test, risk)[0]
    plain_cindex = concordance_index_censored(
        y_test["sold"], y_test["days_on_lot"], risk
    )[0]
    return {
        "c_index_ipcw": float(ipcw_cindex),
        "c_index_censored": float(plain_cindex),
        "integrated_brier_score": float(
            integrated_brier_score(y_train, y_test, survival_ibs, ibs_times)
        ),
        **{
            f"auc_{int(time)}": float(auc)
            for time, auc in zip(EVALUATION_TIMES, aucs, strict=True)
        },
    }


def _km_median(y_train: np.ndarray) -> float:
    event_times, survival = kaplan_meier_estimator(
        y_train["sold"], y_train["days_on_lot"]
    )
    reached = np.flatnonzero(survival <= 0.5)
    return float(event_times[reached[0]]) if len(reached) else float(event_times[-1])


def run_training(
    data_path: Path = DATA_PATH,
    *,
    seed: int = RANDOM_SEED,
    n_estimators: int = 300,
    fair_value_model: FairValueModel | None = None,
    fair_value_trees: int = 220,
) -> dict[str, Any]:
    """Train fair-value, RSF, Cox, and marginal KM baselines; persist outputs."""
    inventory = pd.read_parquet(data_path)
    validate_inventory_df(inventory)
    if n_estimators < 1 or fair_value_trees < 1:
        raise ValueError("Tree counts must be positive.")
    train_df, test_df = split_inventory(inventory, seed=seed)
    y_train = to_sksurv_y(train_df)
    y_test = to_sksurv_y(test_df)

    fair_model = fair_value_model or fit_fair_value(
        train_df,
        seed=seed,
        n_estimators=fair_value_trees,
    )
    if fair_model._training_vins != frozenset(train_df["vin_id"].astype(str)):
        raise ValueError("Pre-fitted fair-value model does not match training rows.")
    train_fair = fair_model.oof_predict(train_df)
    test_fair = fair_model.predict(test_df)
    train_with_position = train_df.copy()
    test_with_position = test_df.copy()
    train_with_position["price_position"] = (
        train_with_position["price_ask"].to_numpy(dtype=float)
        - train_fair.to_numpy(dtype=float)
    ) / train_fair.to_numpy(dtype=float)
    test_with_position["price_position"] = (
        test_with_position["price_ask"].to_numpy(dtype=float)
        - test_fair.to_numpy(dtype=float)
    ) / test_fair.to_numpy(dtype=float)

    feature_pipeline = FeaturePipeline()
    x_train = feature_pipeline.fit_transform(train_with_position)
    x_test = feature_pipeline.transform(test_with_position)

    rsf = RandomSurvivalForest(
        n_estimators=n_estimators,
        min_samples_leaf=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )
    rsf.fit(x_train, y_train)

    cox_pipeline = _cox_pipeline()
    cox_pipeline.fit(feature_pipeline.pre_encoding_, y_train)
    cox_features_test = feature_pipeline.last_pre_encoding_
    if cox_features_test is None:
        raise RuntimeError("Cox test features were not retained.")

    ibs_times = _ibs_grid(y_train, y_test)
    auc_times_for_km = EVALUATION_TIMES
    km_survival = _km_curve(y_train, ibs_times)
    metrics = {
        "split": {
            "seed": seed,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "stratified_on": "sold",
        },
        "models": {
            "RSF": _metric_row(
                rsf, x_test, y_train, y_test, ibs_times
            ),
            "CoxPH": _metric_row(
                cox_pipeline,
                cox_features_test,
                y_train,
                y_test,
                ibs_times,
            ),
            "Kaplan-Meier": _metric_row(
                None,
                x_test,
                y_train,
                y_test,
                ibs_times,
                km_survival=km_survival,
            ),
        },
        "evaluation_times_days": auc_times_for_km.tolist(),
        "ibs_time_grid_days": {
            "minimum": float(ibs_times[0]),
            "maximum": float(ibs_times[-1]),
            "n": int(len(ibs_times)),
        },
        "fair_value": {
            **fair_model.oof_metrics,
            "oof_folds": 5,
            "feature_columns": list(fair_model.feature_columns),
        },
        "t_normal_days": {
            "config_default": T_NORMAL_DAYS,
            "suggested_km_training_median": _km_median(y_train),
        },
        "rsf_parameters": {
            "n_estimators": n_estimators,
            "min_samples_leaf": 15,
            "max_features": "sqrt",
            "n_jobs": -1,
            "random_state": seed,
        },
        "random_search": {
            "performed": False,
            "reason": "The requested RSF hyperparameters were fixed; no tuning was run.",
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fair_model.save(FAIR_VALUE_PATH)
    full_fair_predictions = fair_model.predict(inventory)
    known_fair_by_vin = dict(
        zip(inventory["vin_id"].astype(str), full_fair_predictions, strict=True)
    )
    known_fair_by_vin.update(
        dict(zip(train_df["vin_id"].astype(str), train_fair, strict=True))
    )
    bundle = {
        "model": rsf,
        "feature_pipeline": feature_pipeline,
        "fair_values_by_vin": {
            key: float(value) for key, value in known_fair_by_vin.items()
        },
        "training_vin_ids": train_df["vin_id"].astype(str).tolist(),
    }
    joblib.dump(bundle, RSF_BASELINE_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    from src.detect.stall import detect_stalls

    flags = detect_stalls(
        inventory,
        model_bundle=bundle,
        fair_value_model=fair_model,
        output_path=MODEL_DIR / "stall_flags_phase2_old.parquet",
    )
    print(f"Train/test rows: {len(train_df)}/{len(test_df)}")
    print("Test metrics:")
    print(pd.DataFrame(metrics["models"]).T.to_string(float_format=lambda value: f"{value:.4f}"))
    print(
        "Fair value OOF vs asking price: "
        f"R2={fair_model.oof_metrics['oof_r2_price_ask_usd']:.4f}, "
        f"MAE=${fair_model.oof_metrics['oof_mae_price_ask_usd']:,.2f}"
    )
    print(
        "T_NORMAL_DAYS: config default="
        f"{T_NORMAL_DAYS:g}, suggested training KM median="
        f"{metrics['t_normal_days']['suggested_km_training_median']:g}"
    )
    print(f"Unsolved inventory rows flagged: {int(flags['stalled'].sum())}/{len(flags)}")
    print(f"Saved: {RSF_BASELINE_PATH}, {FAIR_VALUE_PATH}, {METRICS_PATH}")
    return metrics


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--trees", type=int, default=300)
    args = parser.parse_args()
    run_training(seed=args.seed, n_estimators=args.trees)


if __name__ == "__main__":
    main()
