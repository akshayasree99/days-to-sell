"""Offline RSF curve generation for the read-only console export."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.detect.crossfit import CrossFittedRSF


def build_oof_curves(
    inventory: pd.DataFrame,
    crossfit_features: pd.DataFrame,
    plans: list[dict[str, Any]],
    *,
    times: np.ndarray | None = None,
) -> pd.DataFrame:
    """Score before/after plan curves with each VIN's held-out RSF only."""
    requested = np.arange(366, dtype=float) if times is None else np.asarray(times, dtype=float)
    if requested.ndim != 1 or len(requested) == 0 or not np.isfinite(requested).all():
        raise ValueError("Curve times must be a non-empty finite vector.")
    prepared = inventory.merge(
        crossfit_features,
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    if prepared[["fold", "price_fair_hat", "price_position"]].isna().any().any():
        raise ValueError("Cross-fit features are missing for curve generation.")
    prepared_by_vin = prepared.set_index(prepared["vin_id"].astype(str), drop=False)
    crossfit = CrossFittedRSF.load()
    records: list[dict[str, Any]] = []

    for plan in plans:
        vin = str(plan["vin_id"])
        if vin not in prepared_by_vin.index:
            raise ValueError(f"No inventory row exists for planned VIN {vin}.")
        base = prepared_by_vin.loc[vin]
        fold = int(base["fold"])
        before = base.to_dict()
        rows = [before]
        curve_types = ["before"]
        if plan.get("edits"):
            after = base.to_dict()
            after_values = plan.get("selected_feature_values") or {}
            for feature, value in after_values.items():
                after[feature] = value
            if (
                float(after["price_ask"]) != float(before["price_ask"])
                or float(after["price_position"]) != float(before["price_position"])
            ):
                raise ValueError(f"Price changed in planned edits for VIN {vin}.")
            rows.append(after)
            curve_types.append("after")
        hybrid_rows = pd.DataFrame(rows)
        bundle = crossfit._bundle_for(hybrid_rows, fold)
        matrix = bundle["feature_pipeline"].transform(hybrid_rows)
        model = bundle["model"]
        model_times = np.asarray(model.unique_times_, dtype=float)
        evaluation_times = np.clip(requested, model_times[0], model_times[-1])
        functions = model.predict_survival_function(matrix)
        curves = np.vstack(
            [
                np.clip(np.asarray(function(evaluation_times), dtype=float), 0.0, 1.0)
                for function in functions
            ]
        )
        curves[:, requested == 0.0] = 1.0
        for curve_type, values in zip(curve_types, curves, strict=True):
            if np.any(np.diff(values) > 1e-10):
                raise RuntimeError(f"Non-monotone RSF curve for VIN {vin} ({curve_type}).")
            records.extend(
                {
                    "vin_id": vin,
                    "fold": fold,
                    "curve_type": curve_type,
                    "day": float(day),
                    "S_hat": float(value),
                    "method": "RSF model estimate",
                }
                for day, value in zip(requested, values, strict=True)
            )
    curves_frame = pd.DataFrame(records)
    if curves_frame.empty:
        raise ValueError("No survival curves were generated.")
    return curves_frame
