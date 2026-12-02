"""Cross-fitted XGBoost fair-value estimates using vehicle attributes only."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from src.common.config import PROJECT_ROOT, RANDOM_SEED

FAIR_VALUE_FEATURES = (
    "make",
    "model",
    "trim",
    "age_months",
    "mileage",
    "region",
    "season",
)
CATEGORICAL_FEATURES = ("make", "model", "trim", "region", "season")
NUMERIC_FEATURES = ("age_months", "mileage")
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fair_value.joblib"


def _fair_value_matrix(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FAIR_VALUE_FEATURES if column not in df]
    if missing:
        raise ValueError(f"Fair-value input is missing columns: {', '.join(missing)}")
    matrix = df.loc[:, list(FAIR_VALUE_FEATURES)].copy()
    for column in CATEGORICAL_FEATURES:
        matrix[column] = matrix[column].astype("string")
    for column in NUMERIC_FEATURES:
        matrix[column] = pd.to_numeric(matrix[column], errors="raise").astype(float)
    if matrix.isna().any().any():
        raise ValueError("Fair-value features cannot contain null values.")
    return matrix


def _new_estimator(seed: int, n_estimators: int = 220) -> Pipeline:
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_FEATURES),
            ),
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        ],
        remainder="drop",
    )
    regressor = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        tree_method="hist",
        device="cpu",
        n_jobs=4,
        random_state=seed,
    )
    return Pipeline([("encoder", encoder), ("regressor", regressor)])


@dataclass
class FairValueModel:
    """Full-data fair-value model plus stored five-fold OOF predictions."""

    estimator: Pipeline
    oof_predictions_by_vin: dict[str, float]
    oof_metrics: dict[str, float]
    feature_columns: tuple[str, ...] = FAIR_VALUE_FEATURES
    _training_vins: frozenset[str] = field(default_factory=frozenset)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Predict asking-price baselines in dollars for rows not necessarily seen."""
        matrix = _fair_value_matrix(df)
        prediction_log = self.estimator.predict(matrix)
        values = np.exp(np.clip(prediction_log, -20.0, 20.0))
        return pd.Series(values, index=df.index, name="price_fair_hat", dtype=float)

    def oof_predict(self, df: pd.DataFrame) -> pd.Series:
        """Return the stored fold-held-out estimates for previously fitted VINs."""
        if "vin_id" not in df:
            raise ValueError("OOF predictions require a vin_id column.")
        vins = df["vin_id"].astype(str)
        missing = sorted(set(vins) - self._training_vins)
        if missing:
            raise ValueError(
                f"OOF predictions are unavailable for {len(missing)} unseen VIN(s)."
            )
        values = vins.map(self.oof_predictions_by_vin)
        if values.isna().any():
            raise RuntimeError("Stored OOF predictions are incomplete.")
        return pd.Series(
            values.to_numpy(dtype=float),
            index=df.index,
            name="price_fair_hat",
        )

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        """Persist the estimator and OOF audit data with joblib."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "FairValueModel":
        """Load a persisted fair-value model and validate its object type."""
        model: Any = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__} in {path}.")
        return model


def fit_fair_value(
    df: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
    n_estimators: int = 220,
) -> FairValueModel:
    """Cross-fit five vehicle-only models, then fit the deployment model."""
    if "price_ask" not in df or "vin_id" not in df:
        raise ValueError("Fair-value training requires price_ask and vin_id.")
    if df["vin_id"].duplicated().any():
        raise ValueError("vin_id values must be unique for cross-fitting.")
    target = pd.to_numeric(df["price_ask"], errors="raise").to_numpy(dtype=float)
    if len(df) < 5 or not np.isfinite(target).all() or np.any(target <= 0):
        raise ValueError("Need at least five rows and positive finite price_ask values.")

    matrix = _fair_value_matrix(df)
    log_target = np.log(target)
    oof_log = np.empty(len(df), dtype=float)
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive.")
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_number, (train_rows, valid_rows) in enumerate(folds.split(matrix)):
        fold_model = _new_estimator(seed + fold_number + 1, n_estimators)
        fold_model.fit(matrix.iloc[train_rows], log_target[train_rows])
        oof_log[valid_rows] = fold_model.predict(matrix.iloc[valid_rows])

    oof_values = np.exp(np.clip(oof_log, -20.0, 20.0))
    oof_metrics = {
        "oof_r2_price_ask_usd": float(r2_score(target, oof_values)),
        "oof_mae_price_ask_usd": float(mean_absolute_error(target, oof_values)),
        "oof_r2_log_price_ask": float(r2_score(log_target, oof_log)),
        "oof_mae_log_price_ask": float(mean_absolute_error(log_target, oof_log)),
    }

    estimator = _new_estimator(seed, n_estimators)
    estimator.fit(matrix, log_target)
    vins = df["vin_id"].astype(str).to_numpy()
    return FairValueModel(
        estimator=estimator,
        oof_predictions_by_vin=dict(zip(vins, oof_values, strict=True)),
        oof_metrics=oof_metrics,
        _training_vins=frozenset(vins),
    )
