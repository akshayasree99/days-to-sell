"""Exact grouped and nested feature Shapley values for survival-time contrasts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.common.config import LISTING, PHOTO, PRICE
from src.detect.crossfit import CrossFittedRSF
from src.detect.features import FEATURE_COLUMNS, FeaturePipeline

GROUPS = ("photo", "listing", "price", "other")
GROUP_FEATURES: dict[str, tuple[str, ...]] = {
    group: tuple(
        feature for feature in FEATURE_COLUMNS
        if FeaturePipeline.bucket_of(feature) == group
    )
    for group in GROUPS
}
_GROUP_FEATURES_FROM_CONFIG = {
    "photo": set(PHOTO),
    "listing": set(LISTING),
    "price": set(PRICE),
}
if any(set(GROUP_FEATURES[key]) != expected for key, expected in _GROUP_FEATURES_FROM_CONFIG.items()):
    raise RuntimeError("Shapley buckets do not match the shared feature configuration.")
if "price_ask" in FEATURE_COLUMNS:
    raise RuntimeError("price_ask must never enter the explanatory model matrix.")


@dataclass(frozen=True)
class PairAttribution:
    """Exact attribution and audit values for one stalled-car/peer pair."""

    group_phi: dict[str, float]
    feature_phi: dict[str, dict[str, float]]
    t_hat_x: float
    t_hat_ref: float
    method: str
    group_additivity_error: float
    drilldown_additivity_error: dict[str, float]


def build_hybrid(
    stalled_car: pd.Series,
    reference_car: pd.Series,
    groups_from_stalled: frozenset[str] | set[str],
    *,
    focus_bucket: str | None = None,
    feature_mask: int = 0,
) -> dict[str, object]:
    """Build model inputs only; price_position is copied, never recalculated."""
    unknown = set(groups_from_stalled) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown Shapley group(s): {sorted(unknown)}")
    if focus_bucket is not None and focus_bucket not in GROUPS:
        raise ValueError(f"Unknown focus bucket: {focus_bucket}")
    selected = set(groups_from_stalled)
    if focus_bucket in selected:
        raise ValueError("The focused bucket must be excluded from groups_from_stalled.")
    row: dict[str, object] = {"vin_id": str(stalled_car["vin_id"])}
    for group in GROUPS:
        group_features = GROUP_FEATURES[group]
        if group == focus_bucket:
            for index, feature in enumerate(group_features):
                source = stalled_car if feature_mask & (1 << index) else reference_car
                row[feature] = source[feature]
        else:
            source = stalled_car if group in selected else reference_car
            for feature in group_features:
                row[feature] = source[feature]
    if "price_ask" in row:
        raise RuntimeError("Hybrid model inputs must never include price_ask.")
    missing = set(FEATURE_COLUMNS) - set(row)
    if missing:
        raise RuntimeError(f"Hybrid feature construction omitted {sorted(missing)}.")
    return row


def _shapley_values_from_coalitions(
    coalition_values: Mapping[int, float],
    feature_count: int,
) -> list[float]:
    if feature_count < 1:
        raise ValueError("Shapley attribution requires at least one feature.")
    expected_masks = set(range(1 << feature_count))
    if set(coalition_values) != expected_masks:
        raise ValueError("Coalition values must cover every subset exactly.")
    denominator = math.factorial(feature_count)
    result = []
    for feature_index in range(feature_count):
        attribution = 0.0
        for mask in expected_masks:
            if mask & (1 << feature_index):
                continue
            subset_size = mask.bit_count()
            weight = (
                math.factorial(subset_size)
                * math.factorial(feature_count - subset_size - 1)
                / denominator
            )
            attribution += weight * (
                coalition_values[mask | (1 << feature_index)]
                - coalition_values[mask]
            )
        result.append(float(attribution))
    return result


def exact_group_shapley(
    value_function: Callable[[int], float],
    groups: tuple[str, ...] = GROUPS,
) -> tuple[dict[str, float], float]:
    """Evaluate every coalition and return exact Shapley values and error."""
    if len(set(groups)) != len(groups) or not groups:
        raise ValueError("Shapley groups must be non-empty and unique.")
    values = {mask: float(value_function(mask)) for mask in range(1 << len(groups))}
    attributions = _shapley_values_from_coalitions(values, len(groups))
    result = dict(zip(groups, attributions, strict=True))
    delta = values[(1 << len(groups)) - 1] - values[0]
    error = abs(sum(attributions) - delta)
    return result, float(error)


def _outer_group_weight(subset_size: int, group_count: int) -> float:
    return (
        math.factorial(subset_size)
        * math.factorial(group_count - subset_size - 1)
        / math.factorial(group_count)
    )


def _nested_feature_shapley(
    bucket: str,
    context_values: Mapping[tuple[int, int], float],
    group_values: Mapping[int, float],
) -> tuple[dict[str, float], float]:
    """Compute exact nested Shapley values whose feature sum equals the group value."""
    bucket_index = GROUPS.index(bucket)
    features = GROUP_FEATURES[bucket]
    other_group_indexes = tuple(index for index in range(len(GROUPS)) if index != bucket_index)
    other_count = len(other_group_indexes)
    feature_count = len(features)
    feature_result = {feature: 0.0 for feature in features}

    for other_mask in range(1 << other_count):
        full_group_mask = 0
        for bit, group_index in enumerate(other_group_indexes):
            if other_mask & (1 << bit):
                full_group_mask |= 1 << group_index
        outer_weight = _outer_group_weight(other_mask.bit_count(), len(GROUPS))
        for feature_index, feature in enumerate(features):
            marginal_by_subset: dict[int, float] = {}
            for feature_mask in range(1 << feature_count):
                if feature_mask & (1 << feature_index):
                    continue
                lower = context_values[(other_mask, feature_mask)]
                upper = context_values[
                    (other_mask, feature_mask | (1 << feature_index))
                ]
                marginal_by_subset[feature_mask] = upper - lower
            inner = 0.0
            denominator = math.factorial(feature_count)
            for feature_mask, marginal in marginal_by_subset.items():
                weight = (
                    math.factorial(feature_mask.bit_count())
                    * math.factorial(feature_count - feature_mask.bit_count() - 1)
                    / denominator
                )
                inner += weight * marginal
            feature_result[feature] += outer_weight * inner

    expected_group_value = 0.0
    for other_mask in range(1 << other_count):
        full_group_mask = 0
        for bit, group_index in enumerate(other_group_indexes):
            if other_mask & (1 << bit):
                full_group_mask |= 1 << group_index
        outer_weight = _outer_group_weight(other_mask.bit_count(), len(GROUPS))
        expected_group_value += outer_weight * (
            group_values[full_group_mask | (1 << bucket_index)]
            - group_values[full_group_mask]
        )
    error = abs(sum(feature_result.values()) - expected_group_value)
    return feature_result, float(error)


def _coalition_rows(
    stalled_car: pd.Series,
    reference_car: pd.Series,
    *,
    include_nested: bool,
) -> tuple[list[dict[str, object]], dict[int, int], dict[str, dict[tuple[int, int], int]]]:
    """Create group and nested feature coalitions for one contrast."""
    rows: list[dict[str, object]] = []
    group_row_indexes: dict[int, int] = {}
    nested_row_indexes: dict[str, dict[tuple[int, int], int]] = {}
    for group_mask in range(1 << len(GROUPS)):
        from_stalled = frozenset(
            group for index, group in enumerate(GROUPS)
            if group_mask & (1 << index)
        )
        group_row_indexes[group_mask] = len(rows)
        rows.append(build_hybrid(stalled_car, reference_car, from_stalled))
    if include_nested:
        for bucket_index, bucket in enumerate(GROUPS):
            other_indexes = tuple(
                index for index in range(len(GROUPS)) if index != bucket_index
            )
            bucket_rows: dict[tuple[int, int], int] = {}
            feature_count = len(GROUP_FEATURES[bucket])
            for other_mask in range(1 << len(other_indexes)):
                other_groups = frozenset(
                    GROUPS[group_index]
                    for bit, group_index in enumerate(other_indexes)
                    if other_mask & (1 << bit)
                )
                for feature_mask in range(1 << feature_count):
                    key = (other_mask, feature_mask)
                    bucket_rows[key] = len(rows)
                    rows.append(
                        build_hybrid(
                            stalled_car,
                            reference_car,
                            other_groups,
                            focus_bucket=bucket,
                            feature_mask=feature_mask,
                        )
                    )
            nested_row_indexes[bucket] = bucket_rows
    return rows, group_row_indexes, nested_row_indexes


def attribute_pair(
    stalled_car: pd.Series,
    reference_car: pd.Series,
    crossfit_model: CrossFittedRSF,
    *,
    include_nested: bool = True,
    method_override: str | None = None,
) -> PairAttribution:
    """Compute exact four-group Shapley values and additive feature drilldowns."""
    fold = int(stalled_car["fold"])
    if method_override is None:
        endpoint_rows = pd.DataFrame(
            [
                build_hybrid(stalled_car, reference_car, frozenset()),
                build_hybrid(stalled_car, reference_car, frozenset(GROUPS)),
            ]
        )
        endpoint_median = crossfit_model.predict_with_fold(
            endpoint_rows, fold, method="median"
        )
        method = (
            "rmst"
            if endpoint_median["capped"].to_numpy(dtype=bool).any()
            else "median"
        )
    elif method_override in {"median", "rmst"}:
        method = method_override
    else:
        raise ValueError("method_override must be 'median', 'rmst', or None.")
    rows, group_indexes, nested_indexes = _coalition_rows(
        stalled_car,
        reference_car,
        include_nested=include_nested,
    )
    matrix = pd.DataFrame(rows)
    predictions = crossfit_model.predict_with_fold(matrix, fold, method=method)
    predicted_values = predictions["T_hat"].to_numpy(dtype=float)
    group_values = {
        mask: float(predicted_values[index])
        for mask, index in group_indexes.items()
    }
    group_phi_values = _shapley_values_from_coalitions(group_values, len(GROUPS))
    group_phi = dict(zip(GROUPS, group_phi_values, strict=True))
    delta = group_values[(1 << len(GROUPS)) - 1] - group_values[0]
    group_error = abs(sum(group_phi_values) - delta)
    if group_error >= 1e-6:
        raise ArithmeticError(
            f"Group Shapley additivity failed for VIN {stalled_car['vin_id']}: "
            f"{group_error:.3g} days."
        )

    feature_phi: dict[str, dict[str, float]] = {}
    drilldown_errors: dict[str, float] = {}
    for bucket, indexes in nested_indexes.items():
        contexts = {
            key: float(predicted_values[index])
            for key, index in indexes.items()
        }
        feature_phi[bucket], drilldown_errors[bucket] = _nested_feature_shapley(
            bucket, contexts, group_values
        )
        if drilldown_errors[bucket] >= 1e-6:
            raise ArithmeticError(
                f"{bucket} drilldown additivity failed for VIN "
                f"{stalled_car['vin_id']}: {drilldown_errors[bucket]:.3g} days."
            )

    return PairAttribution(
        group_phi=group_phi,
        feature_phi=feature_phi,
        t_hat_x=float(group_values[(1 << len(GROUPS)) - 1]),
        t_hat_ref=float(group_values[0]),
        method=method,
        group_additivity_error=float(group_error),
        drilldown_additivity_error=drilldown_errors,
    )


def group_attribution_for_estimator(
    stalled_car: pd.Series,
    reference_car: pd.Series,
    crossfit_model: CrossFittedRSF,
    *,
    estimator: str,
    method_override: str | None = None,
) -> tuple[dict[str, float], float, float, str, float]:
    """Compute group-level values for Cox or another fold-matched estimator."""
    fold = int(stalled_car["fold"])
    endpoints = pd.DataFrame(
        [
            build_hybrid(stalled_car, reference_car, frozenset()),
            build_hybrid(stalled_car, reference_car, frozenset(GROUPS)),
        ]
    )
    if method_override is None:
        median_endpoints = crossfit_model.predict_with_fold(
            endpoints, fold, estimator=estimator, method="median"
        )
        method = (
            "rmst"
            if median_endpoints["capped"].to_numpy(dtype=bool).any()
            else "median"
        )
    elif method_override in {"median", "rmst"}:
        method = method_override
    else:
        raise ValueError("method_override must be 'median', 'rmst', or None.")
    rows = [
        build_hybrid(
            stalled_car,
            reference_car,
            frozenset(
                group for index, group in enumerate(GROUPS)
                if mask & (1 << index)
            ),
        )
        for mask in range(1 << len(GROUPS))
    ]
    predictions = crossfit_model.predict_with_fold(
        pd.DataFrame(rows), fold, estimator=estimator, method=method
    )
    coalition_values = {
        mask: float(value)
        for mask, value in enumerate(predictions["T_hat"].to_numpy(dtype=float))
    }
    phi_values = _shapley_values_from_coalitions(coalition_values, len(GROUPS))
    error = abs(
        sum(phi_values)
        - (coalition_values[(1 << len(GROUPS)) - 1] - coalition_values[0])
    )
    if error >= 1e-6:
        raise ArithmeticError(f"{estimator} group Shapley additivity failed.")
    return (
        dict(zip(GROUPS, phi_values, strict=True)),
        coalition_values[(1 << len(GROUPS)) - 1],
        coalition_values[0],
        method,
        float(error),
    )
