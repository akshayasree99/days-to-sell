"""Shared configuration for the Detect -> Explain -> Fix foundation.

``avg_daily_views`` is a mediator: listing quality and time on lot can affect
it. It is deliberately excluded from model features and editable features;
keep it only as a display column.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(
    os.environ.get(
        "TEKION_PROJECT_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
).resolve()
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

EXPECTED_GROUPS = {
    "PHOTO",
    "LISTING",
    "PRICE",
    "IMMUTABLE",
    "EDITABLE_NON_PRICE",
}


@dataclass(frozen=True)
class ProjectConfig:
    """Validated, pydantic-free project settings loaded from YAML."""

    stall_survival_threshold: float
    t_normal_days: float
    min_days_saved: int
    low_effort_max: float
    target_mode: str
    gap_tolerance_days: float
    safety_margin_days: float
    require_cox_agreement: bool
    effort_usd_per_point: float
    random_seed: int
    detect_model: str
    snapshot_date: str
    feature_groups: dict[str, tuple[str, ...]]
    effort_cost_per_unit: dict[str, float]
    permitted_ranges: dict[str, tuple[float, float]]
    counterfactual_edit_steps: dict[str, float]
    feature_couplings: tuple[tuple[str, str], ...]
    photo_quality_increase_steps: tuple[float, ...]
    photo_quality_cap_sold_quantile: float


def load_config(path: Path = CONFIG_PATH) -> ProjectConfig:
    """Load YAML settings and reject inconsistent feature/economic settings."""
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Project configuration not found: {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    required = {
        "stall_survival_threshold",
        "t_normal_days",
        "min_days_saved",
        "low_effort_max",
        "target_mode",
        "gap_tolerance_days",
        "safety_margin_days",
        "require_cox_agreement",
        "effort_usd_per_point",
        "random_seed",
        "DETECT_MODEL",
        "snapshot_date",
        "feature_groups",
        "effort_cost_per_unit",
        "permitted_ranges",
        "counterfactual_edit_steps",
        "feature_couplings",
        "fix_action_grid",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(missing)}")

    groups_raw = raw["feature_groups"]
    if not isinstance(groups_raw, dict):
        raise ValueError("feature_groups must be a YAML mapping.")
    if set(groups_raw) != EXPECTED_GROUPS:
        missing_groups = sorted(EXPECTED_GROUPS - set(groups_raw))
        extra_groups = sorted(set(groups_raw) - EXPECTED_GROUPS)
        raise ValueError(
            f"feature_groups must contain exactly {sorted(EXPECTED_GROUPS)}; "
            f"missing={missing_groups}, extra={extra_groups}"
        )
    feature_groups: dict[str, tuple[str, ...]] = {}
    for group, values in groups_raw.items():
        if not isinstance(values, list) or not all(
            isinstance(value, str) and value for value in values
        ):
            raise ValueError(f"feature_groups.{group} must be a list of column names.")
        if len(values) != len(set(values)):
            raise ValueError(f"feature_groups.{group} contains duplicate columns.")
        feature_groups[group] = tuple(values)

    editable = set(feature_groups["EDITABLE_NON_PRICE"])
    if "price_ask" in editable or "price_position" in editable:
        raise ValueError("Asking price and price_position must never be editable.")
    if "avg_daily_views" in editable or any(
        "avg_daily_views" in values for values in feature_groups.values()
    ):
        raise ValueError("avg_daily_views is display-only, not a feature-group member.")

    costs_raw = raw["effort_cost_per_unit"]
    ranges_raw = raw["permitted_ranges"]
    if not isinstance(costs_raw, dict) or not isinstance(ranges_raw, dict):
        raise ValueError("effort_cost_per_unit and permitted_ranges must be mappings.")
    if set(costs_raw) != editable:
        raise ValueError(
            "effort_cost_per_unit keys must exactly match EDITABLE_NON_PRICE."
        )
    if set(ranges_raw) != editable:
        raise ValueError("permitted_ranges keys must exactly match EDITABLE_NON_PRICE.")

    costs = {name: float(value) for name, value in costs_raw.items()}
    if any(value < 0 for value in costs.values()):
        raise ValueError("Effort costs must be non-negative.")
    permitted_ranges: dict[str, tuple[float, float]] = {}
    for name, bounds in ranges_raw.items():
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(isinstance(value, (int, float)) for value in bounds)
        ):
            raise ValueError(f"permitted_ranges.{name} must be [minimum, maximum].")
        minimum, maximum = float(bounds[0]), float(bounds[1])
        if minimum > maximum:
            raise ValueError(f"permitted_ranges.{name} minimum exceeds maximum.")
        permitted_ranges[name] = (minimum, maximum)

    steps_raw = raw["counterfactual_edit_steps"]
    couplings_raw = raw["feature_couplings"]
    if not isinstance(steps_raw, dict) or set(steps_raw) != editable:
        raise ValueError(
            "counterfactual_edit_steps keys must exactly match EDITABLE_NON_PRICE."
        )
    counterfactual_edit_steps = {
        name: float(value) for name, value in steps_raw.items()
    }
    if any(value <= 0 for value in counterfactual_edit_steps.values()):
        raise ValueError("Counterfactual edit steps must be positive.")
    if not isinstance(couplings_raw, list):
        raise ValueError("feature_couplings must be a list of feature-name pairs.")
    feature_couplings_list = []
    for pair in couplings_raw:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(value, str) and value in editable for value in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError(
                "Each feature_couplings entry must contain two distinct editable features."
            )
        feature_couplings_list.append((pair[0], pair[1]))
    feature_couplings = tuple(feature_couplings_list)

    threshold = float(raw["stall_survival_threshold"])
    normal_days = float(raw["t_normal_days"])
    min_days_saved = int(raw["min_days_saved"])
    low_effort_max = float(raw["low_effort_max"])
    target_mode = str(raw["target_mode"]).lower()
    gap_tolerance_days = float(raw["gap_tolerance_days"])
    safety_margin_days = float(raw["safety_margin_days"])
    if not isinstance(raw["require_cox_agreement"], bool):
        raise ValueError("require_cox_agreement must be a YAML boolean.")
    require_cox_agreement = raw["require_cox_agreement"]
    effort_usd_per_point = float(raw["effort_usd_per_point"])
    random_seed = int(raw["random_seed"])
    detect_model = str(raw["DETECT_MODEL"]).lower()
    snapshot_date = str(raw["snapshot_date"])
    if not 0 < threshold < 1:
        raise ValueError("stall_survival_threshold must be between 0 and 1.")
    if normal_days <= 0 or min_days_saved < 0:
        raise ValueError("t_normal_days must be positive and min_days_saved non-negative.")
    if low_effort_max < 0:
        raise ValueError("low_effort_max must be non-negative.")
    if target_mode not in {"peer_parity", "fixed_t_normal"}:
        raise ValueError("target_mode must be 'peer_parity' or 'fixed_t_normal'.")
    if gap_tolerance_days < 0 or safety_margin_days < 0:
        raise ValueError("Gap tolerance and safety margin must be non-negative.")
    if effort_usd_per_point < 0:
        raise ValueError("effort_usd_per_point must be non-negative.")
    if detect_model not in {"rsf", "cox"}:
        raise ValueError("DETECT_MODEL must be either 'rsf' or 'cox'.")
    if not snapshot_date:
        raise ValueError("snapshot_date must be a non-empty ISO date string.")

    action_grid_raw = raw["fix_action_grid"]
    if not isinstance(action_grid_raw, dict):
        raise ValueError("fix_action_grid must be a YAML mapping.")
    if set(action_grid_raw) != {
        "photo_quality_increase_steps",
        "photo_quality_cap_sold_quantile",
    }:
        raise ValueError(
            "fix_action_grid must define photo_quality_increase_steps and "
            "photo_quality_cap_sold_quantile."
        )
    quality_steps_raw = action_grid_raw["photo_quality_increase_steps"]
    if (
        not isinstance(quality_steps_raw, list)
        or not quality_steps_raw
        or not all(isinstance(value, (int, float)) for value in quality_steps_raw)
    ):
        raise ValueError("photo_quality_increase_steps must be a non-empty number list.")
    quality_steps = tuple(float(value) for value in quality_steps_raw)
    if any(value <= 0 for value in quality_steps) or tuple(sorted(set(quality_steps))) != quality_steps:
        raise ValueError(
            "photo_quality_increase_steps must be positive, unique, and ascending."
        )
    quality_quantile = float(action_grid_raw["photo_quality_cap_sold_quantile"])
    if not 0 < quality_quantile <= 1:
        raise ValueError("photo_quality_cap_sold_quantile must be in (0, 1].")

    return ProjectConfig(
        stall_survival_threshold=threshold,
        t_normal_days=normal_days,
        min_days_saved=min_days_saved,
        low_effort_max=low_effort_max,
        target_mode=target_mode,
        gap_tolerance_days=gap_tolerance_days,
        safety_margin_days=safety_margin_days,
        require_cox_agreement=require_cox_agreement,
        effort_usd_per_point=effort_usd_per_point,
        random_seed=random_seed,
        detect_model=detect_model,
        snapshot_date=snapshot_date,
        feature_groups=feature_groups,
        effort_cost_per_unit=costs,
        permitted_ranges=permitted_ranges,
        counterfactual_edit_steps=counterfactual_edit_steps,
        feature_couplings=feature_couplings,
        photo_quality_increase_steps=quality_steps,
        photo_quality_cap_sold_quantile=quality_quantile,
    )


PROJECT_CONFIG = load_config()
STALL_SURVIVAL_THRESHOLD = PROJECT_CONFIG.stall_survival_threshold
T_NORMAL_DAYS = PROJECT_CONFIG.t_normal_days
MIN_DAYS_SAVED = PROJECT_CONFIG.min_days_saved
LOW_EFFORT_MAX = PROJECT_CONFIG.low_effort_max
TARGET_MODE = PROJECT_CONFIG.target_mode
GAP_TOLERANCE_DAYS = PROJECT_CONFIG.gap_tolerance_days
SAFETY_MARGIN_DAYS = PROJECT_CONFIG.safety_margin_days
REQUIRE_COX_AGREEMENT = PROJECT_CONFIG.require_cox_agreement
EFFORT_USD_PER_POINT = PROJECT_CONFIG.effort_usd_per_point
RANDOM_SEED = PROJECT_CONFIG.random_seed
DETECT_MODEL = PROJECT_CONFIG.detect_model

PHOTO = list(PROJECT_CONFIG.feature_groups["PHOTO"])
LISTING = list(PROJECT_CONFIG.feature_groups["LISTING"])
PRICE = list(PROJECT_CONFIG.feature_groups["PRICE"])
IMMUTABLE = list(PROJECT_CONFIG.feature_groups["IMMUTABLE"])
EDITABLE_NON_PRICE = list(PROJECT_CONFIG.feature_groups["EDITABLE_NON_PRICE"])
EFFORT_COST_PER_UNIT = dict(PROJECT_CONFIG.effort_cost_per_unit)
PERMITTED_RANGES = dict(PROJECT_CONFIG.permitted_ranges)
COUNTERFACTUAL_EDIT_STEPS = dict(PROJECT_CONFIG.counterfactual_edit_steps)
FEATURE_COUPLINGS = tuple(PROJECT_CONFIG.feature_couplings)
PHOTO_QUALITY_INCREASE_STEPS = tuple(PROJECT_CONFIG.photo_quality_increase_steps)
PHOTO_QUALITY_CAP_SOLD_QUANTILE = PROJECT_CONFIG.photo_quality_cap_sold_quantile
DISPLAY_ONLY_COLUMNS = ("avg_daily_views",)
