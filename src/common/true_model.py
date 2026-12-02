"""Synthetic ground-truth evaluators for post-hoc validation only.

Decision-time Fix code must not import this module or read ground_truth.json.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def true_median_days(
    frame: pd.DataFrame,
    truth: dict[str, Any],
    true_price_positions: np.ndarray | pd.Series | None = None,
) -> pd.Series:
    """Evaluate the stored Weibull AFT median, optionally with true price positions."""
    model = truth["time_to_sell_model"]
    coefficients = model["log_median_coefficients"]
    reference = model["reference_features"]
    if true_price_positions is None:
        fair_by_vin = truth["fair_price_model"]["price_fair_true_by_vin"]
        fair = frame["vin_id"].astype(str).map(fair_by_vin)
        if fair.isna().any():
            raise ValueError("Ground truth is missing a fair price for a VIN.")
        true_position = (
            frame["price_ask"].to_numpy(dtype=float) - fair.to_numpy()
        ) / fair.to_numpy()
    else:
        true_position = np.asarray(true_price_positions, dtype=float)
        if len(true_position) != len(frame) or not np.isfinite(true_position).all():
            raise ValueError("true_price_positions must be finite and aligned with frame.")
    log_median = (
        np.log(float(model["normal_reference_median_days"]))
        + float(coefficients["angle_coverage"])
        * (
            frame["angle_coverage"].to_numpy(dtype=float)
            - float(reference["angle_coverage"])
        )
        + float(coefficients["missing_specs_count"])
        * (
            frame["missing_specs_count"].to_numpy(dtype=float)
            - float(reference["missing_specs_count"])
        )
        + float(coefficients["has_inspection_report"])
        * (
            frame["has_inspection_report"].to_numpy(dtype=float)
            - float(reference["has_inspection_report"])
        )
    )
    nonlinear = model.get("nonlinear_terms")
    if nonlinear:
        quality = frame["photo_quality_score"].to_numpy(dtype=float)
        quality_reference = float(reference["photo_quality_score"])
        curve_strength = float(nonlinear["photo_quality_curve_strength"])
        quality_curve = (
            np.log1p(curve_strength * quality)
            - np.log1p(curve_strength * quality_reference)
        ) / (curve_strength / (1 + curve_strength * quality_reference))
        price_coefficients = nonlinear["price_sensitivity_by_trim"]
        trim_price_effect = np.array(
            [
                price_coefficients[value] * price
                for value, price in zip(frame["trim"], true_position, strict=True)
            ]
        )
        log_median += (
            trim_price_effect
            - 0.75 * quality_curve
            + float(nonlinear["angle_quality_interaction_coefficient"])
            * (
                frame["angle_coverage"].to_numpy(dtype=float)
                - float(reference["angle_coverage"])
            )
            * (quality - quality_reference)
        )
    else:
        log_median += (
            float(coefficients["price_position"])
            * (true_position - float(reference["price_position"]))
            + float(coefficients["photo_quality_score"])
            * (
                frame["photo_quality_score"].to_numpy(dtype=float)
                - float(reference["photo_quality_score"])
            )
        )
    season_effect = coefficients["season"]
    region_effect = coefficients["region"]
    log_median += np.array(
        [
            season_effect[value] - season_effect[reference["season"]]
            for value in frame["season"]
        ]
    )
    log_median += np.array(
        [
            region_effect[value] - region_effect[reference["region"]]
            for value in frame["region"]
        ]
    )
    return pd.Series(
        np.exp(log_median),
        index=frame.index,
        name="true_median_days",
    )
