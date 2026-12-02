"""Out-of-fold scoring for the tuned Detect survival models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis

from src.common.config import PROJECT_ROOT, RANDOM_SEED, STALL_SURVIVAL_THRESHOLD
from src.common.fair_value import FairValueModel, fit_fair_value
from src.common.schema import to_sksurv_y, validate_inventory_df
from src.detect.features import FeaturePipeline
from src.detect.stall import predict_T_hat

LOGGER = logging.getLogger(__name__)
FOLDS_PATH = PROJECT_ROOT / "data" / "processed" / "folds.parquet"
CROSSFIT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "crossfit_features.parquet"
STALL_FLAGS_OOF_PATH = PROJECT_ROOT / "data" / "processed" / "stall_flags_oof.parquet"
FOLD_MODEL_DIR = PROJECT_ROOT / "models" / "rsf_cv"
PRODUCTION_RSF_PATH = PROJECT_ROOT / "models" / "rsf.joblib"
PRODUCTION_COX_PATH = PROJECT_ROOT / "models" / "cox_tuned.joblib"
N_FOLDS = 5
EstimatorName = Literal["rsf", "cox"]


def assign_folds(inventory: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Assign deterministic stratified folds in VIN order, independent of row order."""
    validate_inventory_df(inventory)
    if inventory["vin_id"].duplicated().any():
        raise ValueError("Fold assignment requires unique VINs.")
    ordered = inventory.assign(_vin_sort=inventory["vin_id"].astype(str)).sort_values(
        "_vin_sort", kind="stable"
    )
    fold_ids = np.empty(len(ordered), dtype=np.int8)
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (_, validation_positions) in enumerate(
        splitter.split(
            np.zeros(len(ordered)),
            ordered["sold"].to_numpy(dtype=bool),
        )
    ):
        fold_ids[validation_positions] = fold
    assignments = pd.DataFrame(
        {
            "vin_id": ordered["vin_id"].astype(str).to_numpy(),
            "fold": fold_ids,
        }
    )
    if assignments["vin_id"].duplicated().any() or assignments["fold"].isna().any():
        raise RuntimeError("Fold assignment did not cover every unique VIN exactly once.")
    return assignments


def _with_price_position(
    frame: pd.DataFrame, fair_values: pd.Series
) -> pd.DataFrame:
    result = frame.copy()
    values = fair_values.to_numpy(dtype=float)
    if len(values) != len(result) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Fair-value predictions must be finite, positive, and aligned.")
    result["price_fair_hat"] = values
    result["price_position"] = (
        result["price_ask"].to_numpy(dtype=float) - values
    ) / values
    return result


def _assert_validation_rows(
    frame: pd.DataFrame, fold: int, bundle: dict[str, Any]
) -> None:
    if "vin_id" not in frame:
        raise ValueError("Cross-fitted scoring requires vin_id.")
    routed_vins = set(frame["vin_id"].astype(str))
    trained_vins = set(bundle["training_vin_ids"])
    overlap = routed_vins & trained_vins
    if overlap:
        raise ValueError(
            f"Fold {fold} model trained on {len(overlap)} routed VIN(s); "
            "out-of-fold scoring is not permitted."
        )
    allowed = set(bundle["validation_vin_ids"])
    unexpected = routed_vins - allowed
    if unexpected:
        raise ValueError(
            f"Fold {fold} model cannot score {len(unexpected)} VIN(s) outside its "
            "held-out validation fold."
        )


class CrossFittedRSF:
    """Route each known VIN to its held-out RSF fold and fair-value pipeline."""

    def __init__(
        self,
        fold_by_vin: dict[str, int],
        fold_models: dict[int, dict[str, Any]],
    ) -> None:
        if set(fold_models) != set(range(N_FOLDS)):
            raise ValueError(f"Expected fold models numbered 0 through {N_FOLDS - 1}.")
        self.fold_by_vin = {str(vin): int(fold) for vin, fold in fold_by_vin.items()}
        self.fold_models = fold_models

    @classmethod
    def load(
        cls,
        folds_path: Path = FOLDS_PATH,
        model_dir: Path = FOLD_MODEL_DIR,
    ) -> "CrossFittedRSF":
        if not folds_path.is_file():
            raise FileNotFoundError(f"Fold assignments not found: {folds_path}")
        assignments = pd.read_parquet(folds_path)
        if not {"vin_id", "fold"}.issubset(assignments.columns):
            raise ValueError("Fold assignments need vin_id and fold columns.")
        if assignments["vin_id"].duplicated().any():
            raise ValueError("Fold assignments contain duplicate VINs.")
        fold_by_vin = dict(
            zip(assignments["vin_id"].astype(str), assignments["fold"].astype(int), strict=True)
        )
        models: dict[int, dict[str, Any]] = {}
        for fold in range(N_FOLDS):
            path = model_dir / f"fold_{fold}.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Cross-fit model artifact not found: {path}")
            bundle = joblib.load(path)
            if bundle.get("fold") != fold:
                raise ValueError(f"Fold model metadata does not match {path}.")
            models[fold] = bundle
        instance = cls(fold_by_vin, models)
        for fold, bundle in instance.fold_models.items():
            routed = {
                vin for vin, assigned_fold in instance.fold_by_vin.items()
                if assigned_fold == fold
            }
            if routed != set(bundle["validation_vin_ids"]):
                raise ValueError(f"Fold {fold} artifact and fold map disagree.")
            if routed & set(bundle["training_vin_ids"]):
                raise ValueError(f"Fold {fold} includes trained VINs in validation.")
        return instance

    def fold_for_vin(self, vin_id: str) -> int:
        try:
            return self.fold_by_vin[str(vin_id)]
        except KeyError as exc:
            raise KeyError(f"No cross-fit fold is registered for VIN {vin_id}.") from exc

    def prepare_features(self, inventory: pd.DataFrame) -> pd.DataFrame:
        """Create fold-specific fair-value features without using each row in training."""
        validate_inventory_df(inventory)
        result = inventory.copy()
        vins = result["vin_id"].astype(str)
        missing = sorted(set(vins) - set(self.fold_by_vin))
        if missing:
            raise ValueError(f"No fold assignments for {len(missing)} VIN(s).")
        folds = vins.map(self.fold_by_vin).astype(int)
        result["fold"] = folds.to_numpy()
        result["price_fair_hat"] = np.nan
        for fold in range(N_FOLDS):
            mask = folds.to_numpy() == fold
            rows = result.loc[mask]
            bundle = self.fold_models[fold]
            _assert_validation_rows(rows, fold, bundle)
            fair_model: FairValueModel = bundle["fair_value_model"]
            result.loc[mask, "price_fair_hat"] = fair_model.predict(rows).to_numpy()
        fair = result["price_fair_hat"].to_numpy(dtype=float)
        if not np.isfinite(fair).all() or (fair <= 0).any():
            raise ValueError("Cross-fitted fair-value predictions are invalid.")
        result["price_position"] = (
            result["price_ask"].to_numpy(dtype=float) - fair
        ) / fair
        return result

    def _bundle_for(self, frame: pd.DataFrame, fold: int) -> dict[str, Any]:
        if fold not in self.fold_models:
            raise ValueError(f"Unknown cross-fit fold: {fold}")
        _assert_validation_rows(frame, fold, self.fold_models[fold])
        registered = frame["vin_id"].astype(str).map(self.fold_by_vin)
        if registered.isna().any() or not (registered == fold).all():
            raise ValueError(f"Every row scored by fold {fold} must belong to that fold.")
        return self.fold_models[fold]

    def predict_with_fold(
        self,
        frame: pd.DataFrame,
        fold: int,
        *,
        estimator: EstimatorName = "rsf",
        method: Literal["median", "rmst"] = "median",
    ) -> pd.DataFrame:
        """Predict hybrid rows with the held-out model assigned to their VIN."""
        if "price_position" not in frame:
            raise ValueError("Hybrid scoring requires a fixed price_position value.")
        bundle = self._bundle_for(frame, fold)
        if estimator == "rsf":
            model = bundle["model"]
            pipeline = bundle["feature_pipeline"]
        elif estimator == "cox":
            model = bundle["cox_model"]
            pipeline = bundle["cox_feature_pipeline"]
        else:
            raise ValueError(f"Unsupported cross-fit estimator: {estimator}")
        matrix = pipeline.transform(frame)
        times = np.asarray(model.unique_times_, dtype=float)
        if len(times) == 0:
            raise ValueError(f"Fold {fold} {estimator} model has no observed times.")
        prediction = predict_T_hat(model, matrix, method=method)
        prediction["risk_score"] = np.asarray(model.predict(matrix), dtype=float)
        return prediction

    def predict_risk(self, inventory: pd.DataFrame) -> pd.Series:
        """Return out-of-fold relative-risk scores, indexed like the input."""
        prepared = self.prepare_features(inventory)
        result = pd.Series(np.nan, index=prepared.index, name="risk_score", dtype=float)
        for fold in range(N_FOLDS):
            rows = prepared.loc[prepared["fold"] == fold]
            if rows.empty:
                continue
            bundle = self._bundle_for(rows, fold)
            matrix = bundle["feature_pipeline"].transform(rows)
            result.loc[rows.index] = bundle["model"].predict(matrix)
        if result.isna().any():
            raise RuntimeError("Cross-fitted risk predictions did not cover every VIN.")
        return result

    def predict_survival(
        self, inventory: pd.DataFrame, times: np.ndarray | list[float]
    ) -> pd.DataFrame:
        """Return out-of-fold survival probabilities at requested times."""
        requested = np.asarray(times, dtype=float)
        if requested.ndim != 1 or len(requested) == 0 or not np.isfinite(requested).all():
            raise ValueError("times must be a non-empty vector of finite values.")
        prepared = self.prepare_features(inventory)
        columns = [f"S_hat_{time:g}" for time in requested]
        result = pd.DataFrame(np.nan, index=prepared.index, columns=columns, dtype=float)
        for fold in range(N_FOLDS):
            rows = prepared.loc[prepared["fold"] == fold]
            if rows.empty:
                continue
            bundle = self._bundle_for(rows, fold)
            matrix = bundle["feature_pipeline"].transform(rows)
            model = bundle["model"]
            functions = model.predict_survival_function(matrix)
            model_times = np.asarray(model.unique_times_, dtype=float)
            clipped = np.clip(requested, model_times[0], model_times[-1])
            values = np.vstack(
                [np.asarray(function(clipped), dtype=float) for function in functions]
            )
            result.loc[rows.index, :] = np.clip(values, 0.0, 1.0)
        if result.isna().any().any():
            raise RuntimeError("Cross-fitted survival predictions did not cover every VIN.")
        return result

    def predict_stall_flags(self, prepared_inventory: pd.DataFrame) -> pd.DataFrame:
        """Apply the configured age-conditional stall rule to unsold rows."""
        required = {"fold", "price_fair_hat", "price_position"}
        missing = sorted(required - set(prepared_inventory.columns))
        if missing:
            raise ValueError(
                "Prepared inventory is missing cross-fit columns: " + ", ".join(missing)
            )
        if prepared_inventory["vin_id"].duplicated().any():
            raise ValueError("Stall scoring requires unique VINs.")
        unsold = prepared_inventory.loc[~prepared_inventory["sold"].astype(bool)].copy()
        rows: list[pd.DataFrame] = []
        for fold in range(N_FOLDS):
            fold_rows = unsold.loc[unsold["fold"] == fold]
            if fold_rows.empty:
                continue
            bundle = self._bundle_for(fold_rows, fold)
            matrix = bundle["feature_pipeline"].transform(fold_rows)
            model = bundle["model"]
            functions = model.predict_survival_function(matrix)
            model_times = np.asarray(model.unique_times_, dtype=float)
            ages = fold_rows["days_on_lot"].to_numpy(dtype=float)
            clipped_ages = np.clip(ages, model_times[0], model_times[-1])
            survival_at_age = np.array(
                [
                    float(function(age))
                    for function, age in zip(functions, clipped_ages, strict=True)
                ],
                dtype=float,
            )
            time_predictions = predict_T_hat(model, matrix, method="median")
            rows.append(
                pd.DataFrame(
                    {
                        "vin_id": fold_rows["vin_id"].astype(str).to_numpy(),
                        "fold": fold,
                        "price_fair_hat": fold_rows["price_fair_hat"].to_numpy(dtype=float),
                        "price_position": fold_rows["price_position"].to_numpy(dtype=float),
                        "age": ages,
                        "S_hat_age": np.clip(survival_at_age, 0.0, 1.0),
                        "T_hat": time_predictions["T_hat"].to_numpy(dtype=float),
                        "capped": time_predictions["capped"].to_numpy(dtype=bool),
                        "stalled": survival_at_age < STALL_SURVIVAL_THRESHOLD,
                    },
                    index=fold_rows.index,
                )
            )
        columns = [
            "vin_id", "fold", "price_fair_hat", "price_position",
            "age", "S_hat_age", "T_hat", "capped", "stalled",
        ]
        if not rows:
            return pd.DataFrame(columns=columns)
        result = pd.concat(rows).sort_index().loc[:, columns].reset_index(drop=True)
        if result["vin_id"].duplicated().any():
            raise RuntimeError("A VIN was emitted more than once in OOF stall flags.")
        return result


def fit_crossfitted_models(
    inventory: pd.DataFrame,
    *,
    production_rsf_path: Path = PRODUCTION_RSF_PATH,
    production_cox_path: Path = PRODUCTION_COX_PATH,
    model_dir: Path = FOLD_MODEL_DIR,
    folds_path: Path = FOLDS_PATH,
    seed: int = RANDOM_SEED,
    fair_value_trees: int = 220,
) -> tuple[CrossFittedRSF, pd.DataFrame]:
    """Fit five tuned RSF fold models and fold-matched Cox validation models."""
    validate_inventory_df(inventory)
    if not production_rsf_path.is_file() or not production_cox_path.is_file():
        raise FileNotFoundError(
            "Tuned RSF and Cox artifacts are required before cross-fitted scoring."
        )
    rsf_bundle = joblib.load(production_rsf_path)
    cox_bundle = joblib.load(production_cox_path)
    configuration = rsf_bundle.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("Production RSF artifact does not contain its tuned configuration.")
    cox_alpha = float(cox_bundle["alpha"])
    if fair_value_trees < 1:
        raise ValueError("fair_value_trees must be positive.")
    assignments = assign_folds(inventory, seed=seed)
    folds_path.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(folds_path, index=False)
    fold_by_vin = dict(
        zip(assignments["vin_id"], assignments["fold"].astype(int), strict=True)
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    fold_models: dict[int, dict[str, Any]] = {}
    crossfit_feature_rows = []
    for fold in range(N_FOLDS):
        validation_vins = set(
            assignments.loc[assignments["fold"] == fold, "vin_id"].astype(str)
        )
        validation = inventory.loc[inventory["vin_id"].astype(str).isin(validation_vins)].copy()
        training = inventory.loc[~inventory["vin_id"].astype(str).isin(validation_vins)].copy()
        training_vins = set(training["vin_id"].astype(str))
        if training_vins & validation_vins:
            raise RuntimeError(f"Fold {fold} has overlapping train and validation VINs.")
        fair_model = fit_fair_value(
            training,
            seed=seed + fold * 10_000,
            n_estimators=fair_value_trees,
        )
        train_fair = fair_model.oof_predict(training)
        validation_fair = fair_model.predict(validation)
        train_features = _with_price_position(training, train_fair)
        validation_features = _with_price_position(validation, validation_fair)
        validation_features["fold"] = fold
        crossfit_feature_rows.append(
            validation_features[
                ["vin_id", "fold", "price_fair_hat", "price_position"]
            ]
        )

        rsf_pipeline = FeaturePipeline(encoding=configuration["encoding"])
        x_train_rsf = rsf_pipeline.fit_transform(train_features)
        rsf = RandomSurvivalForest(
            n_estimators=int(configuration["n_estimators"]),
            min_samples_leaf=int(configuration["min_samples_leaf"]),
            min_samples_split=int(configuration["min_samples_split"]),
            max_features=configuration["max_features"],
            max_depth=configuration["max_depth"],
            n_jobs=-1,
            random_state=seed,
        )
        rsf.fit(x_train_rsf, to_sksurv_y(training))

        cox_pipeline = FeaturePipeline(encoding="onehot", scale_numeric=True)
        x_train_cox = cox_pipeline.fit_transform(train_features)
        cox = CoxPHSurvivalAnalysis(alpha=cox_alpha, n_iter=100)
        cox.fit(x_train_cox, to_sksurv_y(training))

        bundle = {
            "fold": fold,
            "model": rsf,
            "feature_pipeline": rsf_pipeline,
            "cox_model": cox,
            "cox_feature_pipeline": cox_pipeline,
            "fair_value_model": fair_model,
            "training_vin_ids": sorted(training_vins),
            "validation_vin_ids": sorted(validation_vins),
            "rsf_configuration": configuration,
            "cox_alpha": cox_alpha,
        }
        artifact = model_dir / f"fold_{fold}.joblib"
        joblib.dump(bundle, artifact, compress=3)
        fold_models[fold] = bundle
        LOGGER.info(
            "Fit cross-fit fold %d: train=%d validation=%d; saved %s",
            fold, len(training), len(validation), artifact,
        )

    feature_predictions = pd.concat(crossfit_feature_rows, ignore_index=True)
    if feature_predictions["vin_id"].nunique() != len(inventory):
        raise RuntimeError("Fold fair-value features do not cover every inventory row.")
    feature_path = PROJECT_ROOT / "data" / "processed" / "crossfit_features.parquet"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    feature_predictions.to_parquet(feature_path, index=False)
    model = CrossFittedRSF(fold_by_vin, fold_models)
    return model, feature_predictions


def run_crossfit(
    data_path: Path = PROJECT_ROOT / "data" / "raw" / "inventory.parquet",
    *,
    seed: int = RANDOM_SEED,
    fair_value_trees: int = 220,
) -> dict[str, Any]:
    """Build fold models and emit out-of-fold stall flags without reading truth."""
    inventory = pd.read_parquet(data_path)
    validate_inventory_df(inventory)
    model, feature_predictions = fit_crossfitted_models(
        inventory,
        seed=seed,
        fair_value_trees=fair_value_trees,
    )
    prepared = inventory.merge(
        feature_predictions,
        on="vin_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_crossfit"),
    )
    if prepared[["fold", "price_fair_hat", "price_position"]].isna().any().any():
        raise RuntimeError("Cross-fitted feature predictions are incomplete.")
    flags = model.predict_stall_flags(prepared)
    STALL_FLAGS_OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(STALL_FLAGS_OOF_PATH, index=False)

    summary = {
        "n_unsold": int((~inventory["sold"].astype(bool)).sum()),
        "n_flagged_oof": int(flags["stalled"].astype(bool).sum()),
        "percent_flagged_oof": float(flags["stalled"].mean() * 100),
        "seed": seed,
        "folds_path": str(FOLDS_PATH),
        "stall_flags_oof_path": str(STALL_FLAGS_OOF_PATH),
    }
    print(json.dumps(summary, indent=2))
    return summary





def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_crossfit()


if __name__ == "__main__":
    main()
