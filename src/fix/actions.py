"""Enumerate feasible, costed non-price edits without changing protected fields."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    COUNTERFACTUAL_EDIT_STEPS,
    EDITABLE_NON_PRICE,
    EFFORT_COST_PER_UNIT,
    FEATURE_COUPLINGS,
    IMMUTABLE,
    PHOTO_QUALITY_CAP_SOLD_QUANTILE,
    PHOTO_QUALITY_INCREASE_STEPS,
    PERMITTED_RANGES,
)

PROTECTED_FIELDS = tuple(
    dict.fromkeys(
        (*IMMUTABLE, "price_position", "avg_daily_views",
         "has_warranty_info", "brightness", "background_clutter")
    )
)


class ActionSpace:
    """Create each deduplicated action row from sold-inventory limits.

    Couplings follow config.yaml: increasing angle coverage raises photo_count
    only when needed to represent those angles; reducing missing specs raises
    spec_completeness_pct by the configured per-spec step, capped at its range.
    No other field is modified.
    """

    def __init__(
        self,
        inventory: pd.DataFrame,
        *,
        quality_steps: tuple[float, ...] | None = None,
    ) -> None:
        if "sold" not in inventory or inventory.empty:
            raise ValueError("ActionSpace requires non-empty inventory with sold labels.")
        sold = inventory.loc[inventory["sold"].astype(bool)]
        if sold.empty:
            raise ValueError("ActionSpace requires at least one sold car.")
        expected_couplings = {
            frozenset(("photo_count", "angle_coverage")),
            frozenset(("missing_specs_count", "spec_completeness_pct")),
        }
        configured_couplings = {frozenset(pair) for pair in FEATURE_COUPLINGS}
        if not expected_couplings.issubset(configured_couplings):
            raise ValueError(
                "Fix action enumeration requires the configured photo-count/angle "
                "and missing-specs/completeness couplings."
            )
        self.max_sold_angle_coverage = int(
            np.floor(pd.to_numeric(sold["angle_coverage"]).max())
        )
        self.photo_quality_cap = float(
            sold["photo_quality_score"].quantile(PHOTO_QUALITY_CAP_SOLD_QUANTILE)
        )
        self.quality_steps = tuple(
            float(value)
            for value in (quality_steps or PHOTO_QUALITY_INCREASE_STEPS)
        )
        if not self.quality_steps or any(value <= 0 for value in self.quality_steps):
            raise ValueError("quality_steps must contain positive increments.")
        if tuple(sorted(set(self.quality_steps))) != self.quality_steps:
            raise ValueError("quality_steps must be unique and ascending.")
        self.inventory = inventory

    @staticmethod
    def _value(row: pd.Series, name: str) -> Any:
        value = row[name]
        return value.item() if hasattr(value, "item") else value

    def _assert_invariants(self, original: pd.Series, candidate: dict[str, Any]) -> None:
        for field in PROTECTED_FIELDS:
            if field not in original.index:
                raise ValueError(f"Action row is missing protected field {field!r}.")
            left = original[field]
            right = candidate[field]
            if pd.isna(left) and pd.isna(right):
                continue
            if left != right:
                raise AssertionError(
                    f"Candidate unexpectedly changes protected field {field!r}."
                )
        for field in original.index:
            if field in EDITABLE_NON_PRICE:
                continue
            left = original[field]
            right = candidate[field]
            if pd.isna(left) and pd.isna(right):
                continue
            if left != right:
                raise AssertionError(
                    f"Candidate unexpectedly changes non-editable field {field!r}."
                )
        for feature in EDITABLE_NON_PRICE:
            old = float(original[feature])
            new = float(candidate[feature])
            lower, upper = PERMITTED_RANGES[feature]
            if not lower <= new <= upper:
                raise AssertionError(f"Candidate {feature}={new} exceeds its permitted range.")
        if float(candidate["angle_coverage"]) < float(original["angle_coverage"]):
            raise AssertionError("Action candidates cannot reduce angle coverage.")
        if float(candidate["photo_quality_score"]) < float(original["photo_quality_score"]):
            raise AssertionError("Action candidates cannot reduce photo quality.")
        if float(candidate["photo_count"]) < float(original["photo_count"]):
            raise AssertionError("Action candidates cannot reduce photo count.")
        if float(candidate["missing_specs_count"]) > float(original["missing_specs_count"]):
            raise AssertionError("Action candidates cannot add missing specifications.")
        if bool(original["has_inspection_report"]) and not bool(
            candidate["has_inspection_report"]
        ):
            raise AssertionError("Action candidates cannot remove an inspection report.")

    def enumerate(self, car_row: pd.Series | dict[str, Any]) -> pd.DataFrame:
        """Return baseline plus every valid feature-row candidate, with effort and edits."""
        original = (
            car_row.copy()
            if isinstance(car_row, pd.Series)
            else pd.Series(dict(car_row))
        )
        required = set(PROTECTED_FIELDS) | set(EDITABLE_NON_PRICE) | {"vin_id"}
        missing = sorted(required - set(original.index))
        if missing:
            raise ValueError("Action row is missing required fields: " + ", ".join(missing))

        old_angle = float(original["angle_coverage"])
        if not old_angle.is_integer():
            raise ValueError("angle_coverage must be an integer.")
        angle_options = [int(old_angle)]
        angle_options.extend(
            range(
                int(old_angle) + 1,
                self.max_sold_angle_coverage + 1,
            )
        )

        old_quality = float(original["photo_quality_score"])
        quality_options = [old_quality]
        for step in self.quality_steps:
            candidate_quality = min(old_quality + step, self.photo_quality_cap)
            if candidate_quality > old_quality + 1e-12 and all(
                abs(candidate_quality - existing) > 1e-10
                for existing in quality_options
            ):
                quality_options.append(float(candidate_quality))

        old_missing = float(original["missing_specs_count"])
        if not old_missing.is_integer():
            raise ValueError("missing_specs_count must be an integer.")
        missing_options = list(range(0, int(old_missing) + 1))
        inspection_options = [bool(original["has_inspection_report"])]
        if not inspection_options[0]:
            inspection_options.append(True)

        candidate_rows: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        completion_step = COUNTERFACTUAL_EDIT_STEPS["spec_completeness_pct"]
        for angle, quality, missing_count, inspection in itertools.product(
            angle_options,
            quality_options,
            missing_options,
            inspection_options,
        ):
            candidate = original.to_dict()
            candidate["angle_coverage"] = int(angle)
            candidate["photo_quality_score"] = float(quality)
            candidate["missing_specs_count"] = int(missing_count)
            candidate["has_inspection_report"] = bool(inspection)
            if angle != int(old_angle):
                candidate["photo_count"] = max(
                    int(original["photo_count"]), int(angle)
                )
            reduction = int(old_missing) - int(missing_count)
            if reduction:
                candidate["spec_completeness_pct"] = min(
                    float(original["spec_completeness_pct"])
                    + completion_step * reduction,
                    PERMITTED_RANGES["spec_completeness_pct"][1],
                )

            key = tuple(candidate[feature] for feature in EDITABLE_NON_PRICE)
            if key in seen:
                continue
            seen.add(key)
            self._assert_invariants(original, candidate)
            edits: list[str] = []
            effort = 0.0
            for feature in EDITABLE_NON_PRICE:
                old = self._value(original, feature)
                new = self._value(pd.Series(candidate), feature)
                change = abs(float(new) - float(old))
                if change > 1e-12:
                    effort += change * EFFORT_COST_PER_UNIT[feature]
                    edits.append(f"{feature}: {old} -> {new}")
            candidate["effort"] = float(effort)
            candidate["edits"] = edits
            candidate["edited_feature_count"] = len(edits)
            candidate_rows.append(candidate)

        result = pd.DataFrame(candidate_rows)
        if result.empty or not (result["effort"] == 0).any():
            raise RuntimeError("The action grid must include an unchanged Delta=0 candidate.")
        result = result.sort_values(
            ["effort", "edited_feature_count", "photo_quality_score",
             "angle_coverage", "missing_specs_count"],
            kind="stable",
        ).reset_index(drop=True)
        return result
