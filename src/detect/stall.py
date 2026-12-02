"""Survival predictions and threshold-based stall flags for unsold inventory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src.common.config import DETECT_MODEL, PROJECT_ROOT, STALL_SURVIVAL_THRESHOLD
from src.common.fair_value import FairValueModel

RSF_PATH = PROJECT_ROOT / "models" / "rsf.joblib"
COX_PATH = PROJECT_ROOT / "models" / "cox_tuned.joblib"
FAIR_VALUE_PATH = PROJECT_ROOT / "models" / "fair_value.joblib"
STALL_FLAGS_PATH = PROJECT_ROOT / "data" / "processed" / "stall_flags.parquet"
MODEL_PATHS = {"rsf": RSF_PATH, "cox": COX_PATH}


def _model_times(model: Any) -> np.ndarray:
    times = np.asarray(model.unique_times_, dtype=float)
    if times.ndim != 1 or len(times) == 0 or np.any(np.diff(times) < 0):
        raise ValueError("Survival model must expose a sorted unique_times_ array.")
    return times


def _functions_on_grid(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    times = _model_times(model)
    functions = model.predict_survival_function(X)
    values = np.vstack(
        [np.asarray(function(times), dtype=float).reshape(-1) for function in functions]
    )
    values = np.clip(values, 0.0, 1.0)
    return times, values


def survival_at(model: Any, X: pd.DataFrame, t: float | np.ndarray) -> np.ndarray:
    """Evaluate the model's right-continuous step curves, clipping to its horizon."""
    times = _model_times(model)
    requested = np.asarray(t, dtype=float)
    if not np.isfinite(requested).all():
        raise ValueError("Prediction time(s) must be finite.")
    clipped = np.clip(requested, times[0], times[-1])
    functions = model.predict_survival_function(X)
    values = np.vstack(
        [np.asarray(function(clipped), dtype=float).reshape(-1) for function in functions]
    )
    values = np.clip(values, 0.0, 1.0)
    return values[:, 0] if requested.ndim == 0 else values


def predict_T_hat(
    model: Any,
    X: pd.DataFrame,
    method: Literal["median", "rmst"] = "median",
    horizon: float | None = None,
) -> pd.DataFrame:
    """Predict median survival time or restricted mean time up to a horizon.

    Median estimates that do not cross 0.5 are capped at the observed model
    horizon and marked ``capped=True``. RMST is integrated as a step function
    from day zero through the clipped horizon; its ``capped`` flag is always
    false because RMST is defined relative to that horizon.
    """
    times, survival = _functions_on_grid(model, X)
    cap = float(times[-1] if horizon is None else np.clip(horizon, times[0], times[-1]))
    if cap <= 0:
        raise ValueError("horizon must be positive.")
    estimates = np.empty(len(X), dtype=float)
    capped = np.zeros(len(X), dtype=bool)

    if method == "median":
        for row, curve in enumerate(survival):
            crossing = np.flatnonzero((times <= cap) & (curve <= 0.5))
            if len(crossing):
                estimates[row] = float(times[crossing[0]])
            else:
                estimates[row] = cap
                capped[row] = True
    elif method == "rmst":
        grid = times[times < cap]
        boundaries = np.concatenate(([0.0], grid, [cap]))
        for row, curve in enumerate(survival):
            area = 0.0
            for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
                if left == 0:
                    probability = 1.0
                else:
                    index = np.searchsorted(times, left, side="right") - 1
                    probability = float(curve[max(index, 0)])
                area += (right - left) * probability
            estimates[row] = area
    else:
        raise ValueError("method must be 'median' or 'rmst'.")

    return pd.DataFrame(
        {"T_hat": estimates, "capped": capped},
        index=X.index,
    )


def days_saved(
    model: Any,
    x: pd.DataFrame,
    x_edit: pd.DataFrame,
    method: Literal["median", "rmst"] = "median",
) -> pd.Series:
    """Return baseline minus edited predicted time; positive means faster sale.

    Median is the default because the held-out edit check had a lower share of
    changes below one day than RMST (25.4% versus 31.2%).
    """
    if not x.index.equals(x_edit.index):
        raise ValueError("Baseline and edited feature matrices must have matching indices.")
    baseline = predict_T_hat(model, x, method=method)["T_hat"]
    edited = predict_T_hat(model, x_edit, method=method)["T_hat"]
    return (baseline - edited).rename("days_saved")


def _attach_price_position(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    fair_value_model: FairValueModel,
) -> pd.DataFrame:
    result = df.copy()
    if "price_position" in result:
        return result
    known = bundle.get("fair_values_by_vin", {})
    vins = result["vin_id"].astype(str)
    fair_values = pd.Series(
        [known.get(vin, np.nan) for vin in vins],
        index=result.index,
        dtype=float,
    )
    unseen = fair_values.isna()
    if unseen.any():
        fair_values.loc[unseen] = fair_value_model.predict(result.loc[unseen]).to_numpy()
    if not np.isfinite(fair_values.to_numpy()).all() or (fair_values <= 0).any():
        raise ValueError("Unable to create finite positive fair-value predictions.")
    result["price_position"] = (
        result["price_ask"].to_numpy(dtype=float) - fair_values.to_numpy(dtype=float)
    ) / fair_values.to_numpy(dtype=float)
    return result


def detect_stalls(
    df_unsold: pd.DataFrame,
    model_bundle: dict[str, Any] | None = None,
    fair_value_model: FairValueModel | None = None,
    output_path: str | Path | None = STALL_FLAGS_PATH,
) -> pd.DataFrame:
    """Flag only unsold cars and optionally write the required parquet output."""
    if model_bundle is None:
        if DETECT_MODEL not in MODEL_PATHS:
            raise ValueError(f"Unsupported DETECT_MODEL setting: {DETECT_MODEL}")
        model_path = MODEL_PATHS[DETECT_MODEL]
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Configured {DETECT_MODEL} model artifact not found: {model_path}"
            )
        model_bundle = joblib.load(model_path)
    if fair_value_model is None and not ("price_position" in df_unsold):
        fair_value_model = FairValueModel.load(FAIR_VALUE_PATH)

    if "sold" not in df_unsold:
        raise ValueError("Inventory data must include the sold event indicator.")
    unsold = df_unsold.loc[~df_unsold["sold"].astype(bool)].copy()
    result_columns = ["vin_id", "age", "S_hat_age", "T_hat", "capped", "stalled"]
    if unsold.empty:
        result = pd.DataFrame(columns=result_columns)
    else:
        if "price_position" not in unsold:
            if fair_value_model is None:
                raise ValueError("A fair-value model is required to score raw inventory.")
            unsold = _attach_price_position(unsold, model_bundle, fair_value_model)
        feature_pipeline = model_bundle["feature_pipeline"]
        model = model_bundle["model"]
        features = feature_pipeline.transform(unsold)
        ages = unsold["days_on_lot"].to_numpy(dtype=float)
        times, survival = _functions_on_grid(model, features)
        clipped_ages = np.clip(ages, times[0], times[-1])
        indices = np.searchsorted(times, clipped_ages, side="right") - 1
        survival_at_age = survival[np.arange(len(unsold)), np.maximum(indices, 0)]
        t_predictions = predict_T_hat(model, features)
        result = pd.DataFrame(
            {
                "vin_id": unsold["vin_id"].astype(str).to_numpy(),
                "age": ages,
                "S_hat_age": survival_at_age,
                "T_hat": t_predictions["T_hat"].to_numpy(),
                "capped": t_predictions["capped"].to_numpy(dtype=bool),
                "stalled": survival_at_age < STALL_SURVIVAL_THRESHOLD,
            },
            index=unsold.index,
        ).loc[:, result_columns]

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(destination, index=False)
    return result.reset_index(drop=True)
