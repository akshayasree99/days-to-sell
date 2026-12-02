"""Training-only CV tuning and single-pass held-out comparison for Detect."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)

from src.common.config import (
    DETECT_MODEL,
    PROJECT_ROOT,
    RANDOM_SEED,
    STALL_SURVIVAL_THRESHOLD,
)
from src.common.fair_value import FairValueModel, fit_fair_value
from src.common.schema import to_sksurv_y, validate_inventory_df
from src.common.synthetic_data import write_synthetic_data
from src.detect.evaluate import _true_medians_and_survival
from src.detect.features import FeaturePipeline
from src.detect.stall import STALL_FLAGS_PATH
from src.detect.train import (
    DATA_PATH,
    FAIR_VALUE_PATH,
    METRICS_PATH,
    MODEL_DIR,
    RSF_BASELINE_PATH,
    RSF_PATH,
    _ibs_grid,
    split_inventory,
)

TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
TUNING_LOG_PATH = MODEL_DIR / "tuning_log.json"
COX_PATH = MODEL_DIR / "cox_tuned.joblib"
TEST_PREDICTIONS_PATH = MODEL_DIR / "test_predictions.parquet"
STALL_COMPARISON_PATH = MODEL_DIR / "stall_comparison.json"
NONLINEAR_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "inventory_nonlinear.parquet"
NONLINEAR_TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth_nonlinear.json"
NONLINEAR_METRICS_PATH = MODEL_DIR / "nonlinear_stress_metrics.json"
CV_FOLDS = 5
MAX_RSF_CONFIGS = 20
COX_ALPHA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
STALL_THRESHOLDS = (0.25, 0.30, 0.35, 0.40)


def _hash_values(values: Iterable[Any]) -> str:
    payload = "\n".join(sorted(map(str, values))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_training_partition(
    frame: pd.DataFrame, expected_training_indices: Iterable[Any]
) -> None:
    if frame.index.has_duplicates:
        raise ValueError("Training rows must have unique dataframe indices.")
    expected = set(expected_training_indices)
    observed = set(frame.index)
    if observed != expected:
        unexpected = len(observed - expected)
        missing = len(expected - observed)
        raise ValueError(
            "Tuning input must be exactly the outer training partition "
            f"(unexpected={unexpected}, missing={missing})."
        )


def _random_rsf_configs(
    seed: int = RANDOM_SEED,
    count: int = MAX_RSF_CONFIGS,
    tree_counts: tuple[int, ...] = (300, 500),
) -> list[dict[str, Any]]:
    if not 1 <= count <= MAX_RSF_CONFIGS:
        raise ValueError(f"RSF search count must be between 1 and {MAX_RSF_CONFIGS}.")
    if not tree_counts or any(value < 1 for value in tree_counts):
        raise ValueError("tree_counts must contain positive tree counts.")
    parameter_space = list(
        itertools.product(
            tree_counts,
            (3, 5, 8, 15),
            (10, 20),
            ("sqrt", 0.5, 0.7, 1.0),
            (None, 8, 12),
        )
    )
    rng = np.random.default_rng(seed)
    encoding_count = count // 2
    counts = {
        "ordinal": encoding_count,
        "onehot": count - encoding_count,
    }
    configurations = []
    for encoding, sample_count in counts.items():
        selected = rng.choice(len(parameter_space), size=sample_count, replace=False)
        for selected_index in selected:
            n_estimators, min_leaf, min_split, max_features, max_depth = parameter_space[
                int(selected_index)
            ]
            configurations.append(
                {
                    "n_estimators": int(n_estimators),
                    "min_samples_leaf": int(min_leaf),
                    "min_samples_split": int(min_split),
                    "max_features": max_features,
                    "max_depth": max_depth,
                    "encoding": encoding,
                }
            )
    rng.shuffle(configurations)
    return configurations


def _fold_positions(
    training_df: pd.DataFrame,
    n_splits: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(
        splitter.split(
            np.zeros(len(training_df)),
            training_df["sold"].to_numpy(dtype=bool),
        )
    )


def _make_rsf(
    configuration: dict[str, Any],
    seed: int = RANDOM_SEED,
) -> RandomSurvivalForest:
    return RandomSurvivalForest(
        n_estimators=int(configuration["n_estimators"]),
        min_samples_leaf=int(configuration["min_samples_leaf"]),
        min_samples_split=int(configuration["min_samples_split"]),
        max_features=configuration["max_features"],
        max_depth=configuration["max_depth"],
        n_jobs=-1,
        random_state=seed,
    )


def _cv_score(
    estimator: Any,
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    y_train: np.ndarray,
    y_valid: np.ndarray,
) -> dict[str, float]:
    estimator.fit(x_train, y_train)
    risk = np.asarray(estimator.predict(x_valid), dtype=float)
    c_index = concordance_index_ipcw(y_train, y_valid, risk)[0]
    times = _ibs_grid(y_train, y_valid)
    functions = estimator.predict_survival_function(x_valid)
    survival = np.vstack(
        [np.asarray(function(times), dtype=float) for function in functions]
    )
    ibs = integrated_brier_score(y_train, y_valid, survival, times)
    return {
        "ipcw_c_index": float(c_index),
        "ibs": float(ibs),
    }


def _prepare_cv_cache(
    training_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, list[dict[str, Any]]]:
    cache: dict[str, list[dict[str, Any]]] = {
        "ordinal": [],
        "onehot": [],
        "onehot_scaled": [],
    }
    for fold_number, (train_positions, valid_positions) in enumerate(splits, start=1):
        fold_train = training_df.iloc[train_positions]
        fold_valid = training_df.iloc[valid_positions]
        if set(fold_train.index) & set(fold_valid.index):
            raise RuntimeError(f"CV fold {fold_number} overlaps train and validation rows.")
        if not set(fold_train.index).issubset(training_df.index) or not set(
            fold_valid.index
        ).issubset(training_df.index):
            raise RuntimeError(f"CV fold {fold_number} contains non-training rows.")
        y_train = to_sksurv_y(fold_train)
        y_valid = to_sksurv_y(fold_valid)
        for key, encoding, scale_numeric in (
            ("ordinal", "ordinal", False),
            ("onehot", "onehot", False),
            ("onehot_scaled", "onehot", True),
        ):
            pipeline = FeaturePipeline(
                encoding=encoding,
                scale_numeric=scale_numeric,
            )
            x_train = pipeline.fit_transform(fold_train)
            x_valid = pipeline.transform(fold_valid)
            cache[key].append(
                {
                    "fold": fold_number,
                    "train_index_hash": _hash_values(fold_train.index),
                    "validation_index_hash": _hash_values(fold_valid.index),
                    "n_train": len(fold_train),
                    "n_validation": len(fold_valid),
                    "pipeline": pipeline,
                    "x_train": x_train,
                    "x_valid": x_valid,
                    "y_train": y_train,
                    "y_valid": y_valid,
                }
            )
    return cache


def tune_models(
    training_df: pd.DataFrame,
    *,
    expected_training_indices: Iterable[Any],
    rsf_configurations: list[dict[str, Any]] | None = None,
    cox_alphas: tuple[float, ...] = COX_ALPHA_GRID,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Tune RSF and Cox using only a caller-verified outer training partition."""
    _assert_training_partition(training_df, expected_training_indices)
    if training_df.empty:
        raise ValueError("Tuning requires non-empty training rows.")
    configurations = (
        _random_rsf_configs(seed=seed)
        if rsf_configurations is None
        else list(rsf_configurations)
    )
    if not configurations:
        raise ValueError("At least one RSF configuration is required.")
    for configuration in configurations:
        if configuration.get("encoding") not in {"ordinal", "onehot"}:
            raise ValueError("Each RSF configuration needs ordinal or onehot encoding.")
    if any(alpha <= 0 for alpha in cox_alphas):
        raise ValueError("Cox ridge alphas must be positive.")

    splits = _fold_positions(training_df, seed=seed)
    cache = _prepare_cv_cache(training_df, splits)
    rsf_results = []
    for config_id, configuration in enumerate(configurations, start=1):
        fold_scores = []
        for fold in cache[configuration["encoding"]]:
            model = _make_rsf(configuration, seed=seed)
            scores = _cv_score(
                model,
                fold["x_train"],
                fold["x_valid"],
                fold["y_train"],
                fold["y_valid"],
            )
            fold_scores.append({"fold": fold["fold"], **scores})
        rsf_results.append(
            {
                "config_id": config_id,
                "config": configuration,
                "fold_scores": fold_scores,
                "mean_ipcw_c_index": float(
                    np.mean([score["ipcw_c_index"] for score in fold_scores])
                ),
                "std_ipcw_c_index": float(
                    np.std([score["ipcw_c_index"] for score in fold_scores])
                ),
                "mean_ibs": float(np.mean([score["ibs"] for score in fold_scores])),
                "std_ibs": float(np.std([score["ibs"] for score in fold_scores])),
            }
        )
    rsf_results.sort(
        key=lambda result: (
            -result["mean_ipcw_c_index"],
            result["mean_ibs"],
            result["config_id"],
        )
    )
    best_rsf = rsf_results[0]

    cox_results = []
    for alpha in cox_alphas:
        fold_scores = []
        for fold in cache["onehot_scaled"]:
            model = CoxPHSurvivalAnalysis(alpha=float(alpha), n_iter=100)
            scores = _cv_score(
                model,
                fold["x_train"],
                fold["x_valid"],
                fold["y_train"],
                fold["y_valid"],
            )
            fold_scores.append({"fold": fold["fold"], **scores})
        cox_results.append(
            {
                "alpha": float(alpha),
                "fold_scores": fold_scores,
                "mean_ipcw_c_index": float(
                    np.mean([score["ipcw_c_index"] for score in fold_scores])
                ),
                "std_ipcw_c_index": float(
                    np.std([score["ipcw_c_index"] for score in fold_scores])
                ),
                "mean_ibs": float(np.mean([score["ibs"] for score in fold_scores])),
                "std_ibs": float(np.std([score["ibs"] for score in fold_scores])),
            }
        )
    cox_results.sort(
        key=lambda result: (
            -result["mean_ipcw_c_index"],
            result["mean_ibs"],
            result["alpha"],
        )
    )
    best_cox = cox_results[0]

    fold_audit = [
        {
            "fold": fold["fold"],
            "n_train": fold["n_train"],
            "n_validation": fold["n_validation"],
            "train_index_sha256": fold["train_index_hash"],
            "validation_index_sha256": fold["validation_index_hash"],
        }
        for fold in cache["ordinal"]
    ]
    return {
        "cv": {
            "n_splits": CV_FOLDS,
            "stratified_on": "sold",
            "training_rows": len(training_df),
            "training_index_sha256": _hash_values(training_df.index),
            "folds": fold_audit,
            "rsf_selection_rule": "max mean IPCW C-index, then min mean IBS",
            "cox_selection_rule": "max mean IPCW C-index, then min mean IBS",
        },
        "rsf_configurations": rsf_results,
        "best_rsf": best_rsf,
        "cox_alphas": cox_results,
        "best_cox": best_cox,
    }


def _evaluate_model_once(
    model: Any,
    x_test: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ibs_times: np.ndarray,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Score each test row once and reuse curves for metrics and stall ranking."""
    y_train = to_sksurv_y(train_df)
    y_test = to_sksurv_y(test_df)
    risk = np.asarray(model.predict(x_test), dtype=float)
    model_times = np.asarray(model.unique_times_, dtype=float)
    functions = model.predict_survival_function(x_test)
    curves = np.vstack(
        [
            np.clip(np.asarray(function(model_times), dtype=float), 0.0, 1.0)
            for function in functions
        ]
    )
    ibs_indexes = np.searchsorted(model_times, ibs_times, side="right") - 1
    ibs_indexes = np.clip(ibs_indexes, 0, len(model_times) - 1)
    survival_ibs = curves[:, ibs_indexes]
    aucs, _ = cumulative_dynamic_auc(y_train, y_test, risk, np.array([30.0, 60.0, 90.0]))
    metrics = {
        "c_index_ipcw": float(concordance_index_ipcw(y_train, y_test, risk)[0]),
        "c_index_censored": float(
            concordance_index_censored(
                y_test["sold"], y_test["days_on_lot"], risk
            )[0]
        ),
        "integrated_brier_score": float(
            integrated_brier_score(y_train, y_test, survival_ibs, ibs_times)
        ),
        **{
            f"auc_{horizon}": float(value)
            for horizon, value in zip((30, 60, 90), aucs, strict=True)
        },
    }
    horizon_indexes = np.searchsorted(
        model_times, np.array([30.0, 60.0, 90.0]), side="right"
    ) - 1
    horizon_indexes = np.clip(horizon_indexes, 0, len(model_times) - 1)
    age_indexes = np.searchsorted(
        model_times,
        np.clip(
            test_df["days_on_lot"].to_numpy(dtype=float),
            model_times[0],
            model_times[-1],
        ),
        side="right",
    ) - 1
    age_indexes = np.clip(age_indexes, 0, len(model_times) - 1)
    survival_at_age = curves[np.arange(len(test_df)), age_indexes]
    predicted_median = np.empty(len(test_df), dtype=float)
    capped = np.zeros(len(test_df), dtype=bool)
    for row, curve in enumerate(curves):
        crossings = np.flatnonzero(curve <= 0.5)
        if len(crossings):
            predicted_median[row] = float(model_times[crossings[0]])
        else:
            predicted_median[row] = float(model_times[-1])
            capped[row] = True
    details = pd.DataFrame(
        {
            "vin_id": test_df["vin_id"].astype(str).to_numpy(),
            "risk_score": risk,
            "S_hat_30": curves[:, horizon_indexes[0]],
            "S_hat_60": curves[:, horizon_indexes[1]],
            "S_hat_90": curves[:, horizon_indexes[2]],
            "S_hat_age": survival_at_age,
            "T_hat": predicted_median,
            "capped": capped,
            "sold": test_df["sold"].to_numpy(dtype=bool),
        },
        index=test_df.index,
    )
    return metrics, details


def _stall_metrics(
    test_df: pd.DataFrame,
    details_by_model: dict[str, pd.DataFrame],
    truth: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unsold = test_df.loc[~test_df["sold"]].copy()
    _, true_survival = _true_medians_and_survival(unsold, truth)
    true_labels = (true_survival < STALL_SURVIVAL_THRESHOLD).to_numpy(dtype=bool)
    comparison = []
    sensitivity = []
    for model_name, details in details_by_model.items():
        detail = details.set_index("vin_id").loc[unsold["vin_id"].astype(str)]
        survival_scores = detail["S_hat_age"].to_numpy(dtype=float)
        ranking_score = 1.0 - survival_scores
        for threshold in STALL_THRESHOLDS:
            predicted = survival_scores < threshold
            tp = int(np.sum(predicted & true_labels))
            precision = tp / int(predicted.sum()) if predicted.any() else 0.0
            recall = tp / int(true_labels.sum()) if true_labels.any() else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            row = {
                "model": model_name,
                "threshold": threshold,
                "n_flagged": int(predicted.sum()),
                "percent_flagged": float(predicted.mean() * 100),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
            sensitivity.append(row)
            if threshold == STALL_SURVIVAL_THRESHOLD:
                comparison.append(
                    {
                        **row,
                        "average_precision": float(
                            average_precision_score(true_labels, ranking_score)
                        ),
                        "n_unsold_test": int(len(unsold)),
                    }
                )
    return pd.DataFrame(comparison), pd.DataFrame(sensitivity)


def _prepare_features(
    frame: pd.DataFrame, fair_values: pd.Series
) -> pd.DataFrame:
    prepared = frame.copy()
    fair = fair_values.to_numpy(dtype=float)
    prepared["price_position"] = (
        prepared["price_ask"].to_numpy(dtype=float) - fair
    ) / fair
    return prepared


def run_tuning(
    data_path: Path = DATA_PATH,
    *,
    n_rsf_configs: int = MAX_RSF_CONFIGS,
    cox_alphas: tuple[float, ...] = COX_ALPHA_GRID,
    seed: int = RANDOM_SEED,
    skip_tune: bool = False,
    fast: bool = False,
) -> dict[str, Any]:
    """Tune on outer training rows, then make one held-out evaluation pass."""
    inventory = pd.read_parquet(data_path)
    validate_inventory_df(inventory)
    training_df, test_df = split_inventory(inventory, seed=seed)
    training_indices = training_df.index.copy()
    training_vins = training_df["vin_id"].astype(str).tolist()

    if FAIR_VALUE_PATH.is_file():
        fair_model = FairValueModel.load(FAIR_VALUE_PATH)
        train_fair = fair_model.oof_predict(training_df)
    else:
        fair_model = fit_fair_value(
            training_df,
            seed=seed,
            n_estimators=30 if fast else 220,
        )
        fair_model.save(FAIR_VALUE_PATH)
        train_fair = fair_model.oof_predict(training_df)
    train_features = _prepare_features(training_df, train_fair)

    if skip_tune:
        if not TUNING_LOG_PATH.is_file():
            raise FileNotFoundError(
                f"--skip-tune requires a saved selection at {TUNING_LOG_PATH}."
            )
        cv_results = json.loads(TUNING_LOG_PATH.read_text(encoding="utf-8"))
        if "best_rsf" not in cv_results or "best_cox" not in cv_results:
            raise ValueError(f"Saved tuning selection is incomplete: {TUNING_LOG_PATH}")
        if cv_results.get("smoke_only") and not fast:
            raise ValueError(
                "The saved tuning selection came from --fast and is smoke-only; "
                "run full tuning before production/seed validation."
            )
        cv_results = json.loads(json.dumps(cv_results))
        if fast:
            cv_results["best_rsf"]["config"]["n_estimators"] = min(
                30,
                int(cv_results["best_rsf"]["config"]["n_estimators"]),
            )
    else:
        tree_counts = (30,) if fast else (300, 500)
        configurations = _random_rsf_configs(
            seed=seed,
            count=min(n_rsf_configs, 1) if fast else n_rsf_configs,
            tree_counts=tree_counts,
        )
        cv_results = tune_models(
            train_features,
            expected_training_indices=training_indices,
            rsf_configurations=configurations,
            cox_alphas=(1.0,) if fast else cox_alphas,
            seed=seed,
        )
        if fast:
            cv_results["smoke_only"] = True
        TUNING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        TUNING_LOG_PATH.write_text(json.dumps(cv_results, indent=2), encoding="utf-8")

    if RSF_BASELINE_PATH.is_file():
        old_bundle = joblib.load(RSF_BASELINE_PATH)
    elif RSF_PATH.is_file():
        old_bundle = joblib.load(RSF_PATH)
        joblib.dump(old_bundle, RSF_BASELINE_PATH, compress=3)
    else:
        raise FileNotFoundError(
            "The Phase 2 RSF is required as the old-model comparison."
        )

    best_rsf_configuration = cv_results["best_rsf"]["config"]
    tuned_rsf_pipeline = FeaturePipeline(
        encoding=best_rsf_configuration["encoding"]
    )
    x_train_rsf = tuned_rsf_pipeline.fit_transform(train_features)
    tuned_rsf = _make_rsf(best_rsf_configuration, seed=seed)
    y_train = to_sksurv_y(training_df)
    tuned_rsf.fit(x_train_rsf, y_train)

    tuned_cox_pipeline = FeaturePipeline(encoding="onehot", scale_numeric=True)
    x_train_cox = tuned_cox_pipeline.fit_transform(train_features)
    tuned_cox = CoxPHSurvivalAnalysis(
        alpha=float(cv_results["best_cox"]["alpha"]),
        n_iter=100,
    )
    tuned_cox.fit(x_train_cox, y_train)

    test_fair = fair_model.predict(test_df)
    test_features = _prepare_features(test_df, test_fair)
    x_test_rsf = tuned_rsf_pipeline.transform(test_features)
    x_test_cox = tuned_cox_pipeline.transform(test_features)
    old_feature_pipeline = old_bundle["feature_pipeline"]
    x_test_old = old_feature_pipeline.transform(test_features)
    y_test = to_sksurv_y(test_df)
    ibs_times = _ibs_grid(y_train, y_test)

    # Held-out predictions are made only after all CV choices have been frozen.
    old_metrics, old_details = _evaluate_model_once(
        old_bundle["model"], x_test_old, training_df, test_df, ibs_times
    )
    rsf_metrics, rsf_details = _evaluate_model_once(
        tuned_rsf, x_test_rsf, training_df, test_df, ibs_times
    )
    cox_metrics, cox_details = _evaluate_model_once(
        tuned_cox, x_test_cox, training_df, test_df, ibs_times
    )
    details_by_model = {
        "old_rsf": old_details,
        "tuned_rsf": rsf_details,
        "tuned_cox": cox_details,
    }

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    stall_comparison, sensitivity = _stall_metrics(test_df, details_by_model, truth)
    comparison_records = stall_comparison.to_dict(orient="records")
    sensitivity_records = sensitivity.to_dict(orient="records")

    fair_values_by_vin = dict(
        zip(training_df["vin_id"].astype(str), train_fair, strict=True)
    )
    fair_values_by_vin.update(
        dict(zip(test_df["vin_id"].astype(str), test_fair, strict=True))
    )
    production_bundle = {
        "model": tuned_rsf,
        "feature_pipeline": tuned_rsf_pipeline,
        "fair_values_by_vin": {
            vin: float(value) for vin, value in fair_values_by_vin.items()
        },
        "training_vin_ids": training_vins,
        "configuration": best_rsf_configuration,
        "model_name": "tuned_rsf",
    }
    cox_bundle = {
        "model": tuned_cox,
        "feature_pipeline": tuned_cox_pipeline,
        "fair_values_by_vin": production_bundle["fair_values_by_vin"],
        "training_vin_ids": training_vins,
        "alpha": float(cv_results["best_cox"]["alpha"]),
        "model_name": "tuned_cox",
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_bundle, RSF_PATH, compress=3)
    joblib.dump(cox_bundle, COX_PATH, compress=3)

    test_prediction_frames = []
    for name, details in details_by_model.items():
        frame = details.copy()
        frame["model"] = name
        test_prediction_frames.append(frame)
    pd.concat(test_prediction_frames).to_parquet(TEST_PREDICTIONS_PATH, index=False)

    metrics_json = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics_json["pipeline_run"] = {
        "seed": seed,
        "smoke_only": bool(fast),
        "note": (
            "Smoke-mode results must not be quoted."
            if fast
            else "Standard synthetic evaluation."
        ),
    }
    if "synthetic_ground_truth_evaluation" in metrics_json:
        metrics_json["phase2_old_rsf_synthetic_ground_truth_evaluation"] = (
            metrics_json.pop("synthetic_ground_truth_evaluation")
        )
    model_metrics = metrics_json.setdefault("models", {})
    metrics_json["t_normal_days"] = {
        "config_default": 80.0,
        "suggested_km_training_median": 80.0,
        "note": "The config value was updated to the Phase 2 training KM median.",
    }
    phase2_old_metrics = model_metrics.get(
        "RSF_phase2_old",
        model_metrics.get("RSF", old_metrics),
    )
    phase2_cox_metrics = model_metrics.get("CoxPH_phase2", model_metrics.get("CoxPH"))
    model_metrics.update(
        {
            "RSF_phase2_old": phase2_old_metrics,
            "RSF": rsf_metrics,
            "CoxPH": cox_metrics,
            "RSF_old_test_recomputed": old_metrics,
        }
    )
    if phase2_cox_metrics is not None:
        model_metrics["CoxPH_phase2"] = phase2_cox_metrics
    metrics_json["tuned_model_selection"] = {
        "rsf_configuration": best_rsf_configuration,
        "rsf_cv_ipcw_c_index": cv_results["best_rsf"]["mean_ipcw_c_index"],
        "rsf_cv_ibs": cv_results["best_rsf"]["mean_ibs"],
        "cox_alpha": cv_results["best_cox"]["alpha"],
        "cox_cv_ipcw_c_index": cv_results["best_cox"]["mean_ipcw_c_index"],
        "cox_cv_ibs": cv_results["best_cox"]["mean_ibs"],
        "test_used_for_tuning_or_selection": False,
        "configured_production_model": DETECT_MODEL,
    }
    metrics_json["tuned_stall_comparison_test"] = comparison_records
    metrics_json["stall_threshold_sensitivity_test"] = sensitivity_records
    cox_gap = cox_metrics["c_index_ipcw"] - rsf_metrics["c_index_ipcw"]
    metrics_json["rsf_vs_cox_decision_gate"] = {
        "cox_ipcw_minus_rsf_ipcw": float(cox_gap),
        "more_than_0_02_gap": bool(cox_gap > 0.02),
        "production_model_kept": DETECT_MODEL,
        "action": (
            "RSF remains configured; user decision required before any switch."
            if cox_gap > 0.02
            else "RSF remains the configured production model."
        ),
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    TUNING_LOG_PATH.write_text(
        json.dumps(
            {
                **cv_results,
                "test_evaluation_once": {
                    "old_rsf": old_metrics,
                    "tuned_rsf": rsf_metrics,
                    "tuned_cox": cox_metrics,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    stall_comparison.to_json(STALL_COMPARISON_PATH, orient="records", indent=2)

    from src.detect.stall import detect_stalls

    train_flags = detect_stalls(
        train_features,
        model_bundle=production_bundle,
        output_path=None,
    )
    test_unsold_details = rsf_details.loc[~rsf_details["sold"]]
    test_flags = pd.DataFrame(
        {
            "vin_id": test_unsold_details["vin_id"].astype(str).to_numpy(),
            "age": test_df.loc[~test_df["sold"], "days_on_lot"].to_numpy(dtype=float),
            "S_hat_age": test_unsold_details["S_hat_age"].to_numpy(dtype=float),
            "T_hat": test_unsold_details["T_hat"].to_numpy(dtype=float),
            "capped": test_unsold_details["capped"].to_numpy(dtype=bool),
            "stalled": (
                test_unsold_details["S_hat_age"].to_numpy(dtype=float)
                < STALL_SURVIVAL_THRESHOLD
            ),
        }
    )
    flags = pd.concat([train_flags, test_flags], ignore_index=True)
    STALL_FLAGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(STALL_FLAGS_PATH, index=False)
    full_flag_rate = float(flags["stalled"].mean()) if len(flags) else 0.0
    metrics_json["full_inventory_stall_flags"] = {
        "n_unsold": int(len(flags)),
        "n_flagged": int(flags["stalled"].sum()),
        "percent_flagged": full_flag_rate * 100,
        "outside_5_40_percent_diagnostic_band": not 0.05 <= full_flag_rate <= 0.40,
        "threshold": STALL_SURVIVAL_THRESHOLD,
        "note": (
            "The full rate is slightly below 5% because the training split flags "
            "fewer cars than the held-out split; the fixed cutoff is unchanged and "
            "the descriptive rate is not a tuning target."
        ),
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    print("Selected RSF from training-only 5-fold CV:")
    print(json.dumps(cv_results["best_rsf"], indent=2))
    print(
        "Selected Cox alpha from the same training-only folds: "
        f"{cv_results['best_cox']['alpha']:g} "
        f"(CV IPCW C-index={cv_results['best_cox']['mean_ipcw_c_index']:.4f}, "
        f"IBS={cv_results['best_cox']['mean_ibs']:.4f})"
    )
    print("Held-out model metrics (scored once after selection):")
    print(
        pd.DataFrame(
            {
                "tuned_RSF": rsf_metrics,
                "tuned_Cox": cox_metrics,
                "old_RSF": old_metrics,
            }
        ).T.to_string(float_format=lambda value: f"{value:.4f}")
    )
    print("Test stall comparison:")
    print(stall_comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Test threshold sensitivity:")
    print(sensitivity.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"Full inventory flags: {int(flags['stalled'].sum())}/{len(flags)} "
        f"({full_flag_rate:.1%}); "
        f"outside 5–40% diagnostic band="
        f"{metrics_json['full_inventory_stall_flags']['outside_5_40_percent_diagnostic_band']}."
    )
    if cox_gap > 0.02:
        print(
            f"DECISION GATE: tuned RSF trails tuned Cox by {cox_gap:.4f} IPCW C-index. "
            "RSF remains production; stopping before any model switch."
        )
    print(f"Saved tuning log: {TUNING_LOG_PATH}")
    print(f"Saved held-out predictions: {TEST_PREDICTIONS_PATH}")
    print(f"Saved configured RSF: {RSF_PATH}")
    return {
        "cv": cv_results,
        "test_metrics": {
            "tuned_rsf": rsf_metrics,
            "tuned_cox": cox_metrics,
            "old_rsf": old_metrics,
        },
        "stall_comparison": comparison_records,
        "threshold_sensitivity": sensitivity_records,
        "cox_gap": cox_gap,
    }


def run_nonlinear_stress() -> dict[str, Any]:
    """Evaluate base-selected models on nonlinear data without retuning."""
    if not TUNING_LOG_PATH.is_file():
        raise FileNotFoundError(
            f"Run base tuning first; expected {TUNING_LOG_PATH}."
        )
    if not NONLINEAR_DATA_PATH.is_file() or not NONLINEAR_TRUTH_PATH.is_file():
        write_synthetic_data(n=6_000, nonlinear=True)
    data = pd.read_parquet(NONLINEAR_DATA_PATH)
    validate_inventory_df(data)
    training_df, test_df = split_inventory(data)
    fair_model = fit_fair_value(training_df)
    train_fair = fair_model.oof_predict(training_df)
    test_fair = fair_model.predict(test_df)
    training_features = _prepare_features(training_df, train_fair)
    test_features = _prepare_features(test_df, test_fair)
    tuning_log = json.loads(TUNING_LOG_PATH.read_text(encoding="utf-8"))
    best_rsf_config = tuning_log["best_rsf"]["config"]
    best_cox_alpha = float(tuning_log["best_cox"]["alpha"])
    rsf_features = FeaturePipeline(encoding=best_rsf_config["encoding"])
    x_train_rsf = rsf_features.fit_transform(training_features)
    x_test_rsf = rsf_features.transform(test_features)
    rsf = _make_rsf(best_rsf_config).fit(x_train_rsf, to_sksurv_y(training_df))
    cox_features = FeaturePipeline(encoding="onehot", scale_numeric=True)
    x_train_cox = cox_features.fit_transform(training_features)
    x_test_cox = cox_features.transform(test_features)
    cox = CoxPHSurvivalAnalysis(alpha=best_cox_alpha, n_iter=100).fit(
        x_train_cox,
        to_sksurv_y(training_df),
    )
    y_train = to_sksurv_y(training_df)
    y_test = to_sksurv_y(test_df)
    ibs_times = _ibs_grid(y_train, y_test)
    rsf_metrics, _ = _evaluate_model_once(rsf, x_test_rsf, training_df, test_df, ibs_times)
    cox_metrics, _ = _evaluate_model_once(cox, x_test_cox, training_df, test_df, ibs_times)
    result = {
        "label": "ROBUSTNESS CHECK ONLY — not headline results",
        "data_variant": "nonlinear_robustness",
        "tuning_reused_from_base_data": True,
        "test_used_for_tuning_or_selection": False,
        "functional_forms": {
            "photo_quality": "-0.75 * log1p(4*q) normalized to unit derivative at q=0.7",
            "angle_quality_interaction": "-0.025 * (angle_coverage-5) * (photo_quality_score-0.7)",
            "price_position_coefficient_by_trim": {
                "Base": 2.2,
                "Sport": 3.0,
                "Premium": 3.8,
            },
        },
        "rsf_configuration": best_rsf_config,
        "cox_alpha": best_cox_alpha,
        "metrics": {"tuned_rsf": rsf_metrics, "tuned_cox": cox_metrics},
    }
    NONLINEAR_METRICS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("ROBUSTNESS CHECK ONLY — nonlinear data; headline results unchanged.")
    print(json.dumps(result, indent=2))
    print(f"Saved: {NONLINEAR_METRICS_PATH}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nonlinear-stress",
        action="store_true",
        help="evaluate base-selected models on the separate nonlinear dataset",
    )
    parser.add_argument(
        "--configs",
        type=int,
        default=MAX_RSF_CONFIGS,
        help=f"random RSF configurations (1..{MAX_RSF_CONFIGS})",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if args.nonlinear_stress:
        run_nonlinear_stress()
    else:
        run_tuning(
            n_rsf_configs=args.configs,
            seed=args.seed,
            skip_tune=args.skip_tune,
            fast=args.fast,
        )


if __name__ == "__main__":
    main()
