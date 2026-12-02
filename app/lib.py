"""Cached, display-only accessors and formatting for the console pages."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.common.config import PROJECT_CONFIG, PROJECT_ROOT

CONSOLE_DIR = PROJECT_ROOT / "data" / "console"
EDIT_PATTERN = re.compile(r"^([a-zA-Z0-9_]+):\s*(.*?)\s*->\s*(.*?)$")


@st.cache_data(show_spinner=False)
def load_units() -> pd.DataFrame:
    """Read the prebuilt, per-unit display bundle."""
    path = CONSOLE_DIR / "units.parquet"
    if not path.is_file():
        raise FileNotFoundError("Run `python -m src.console.export` before the app.")
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_survival_curves() -> pd.DataFrame:
    """Read offline-scored RSF survival curves."""
    path = CONSOLE_DIR / "survival_curves.parquet"
    if not path.is_file():
        raise FileNotFoundError("Run `python -m src.console.export` before the app.")
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_model_health() -> dict[str, Any]:
    path = CONSOLE_DIR / "model_health.json"
    if not path.is_file():
        raise FileNotFoundError("Run `python -m src.console.export` before the app.")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_network_gaps() -> dict[str, Any]:
    path = CONSOLE_DIR / "network_gaps.json"
    if not path.is_file():
        raise FileNotFoundError("Run `python -m src.console.export` before the app.")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_json_list(value: Any) -> list[Any]:
    """Decode a JSON list stored in the Parquet bundle."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        value = value.tolist()
        if isinstance(value, list):
            return value
    decoded = json.loads(str(value))
    if not isinstance(decoded, list):
        raise ValueError("Expected a JSON list in the console bundle.")
    return decoded


def format_days_saved_range(rsf: float, cox: float) -> str:
    """Format rounded model savings without implying false precision."""
    a, b = int(round(float(rsf))), int(round(float(cox)))
    lower, upper = sorted((a, b))
    if lower == upper:
        return f"about {lower} days (RSF-Cox)"
    if lower >= 0:
        return f"about {lower}-{upper} days (RSF-Cox)"
    return f"about {lower} to {upper} days (RSF-Cox)"


def recompute_discount_comparison(
    effort_points: list[float],
    discount_costs: list[float],
    dollars_per_effort_point: float,
) -> dict[str, float | int | None]:
    """Recompute the paired fix-vs-discount summary for the chosen assumption."""
    if dollars_per_effort_point < 0:
        raise ValueError("Dollars per effort point must be non-negative.")
    if len(effort_points) != len(discount_costs):
        raise ValueError("Effort and discount comparison arrays must be aligned.")
    pairs = [
        (float(effort), float(discount))
        for effort, discount in zip(effort_points, discount_costs, strict=True)
        if math.isfinite(float(effort))
        and math.isfinite(float(discount))
        and float(effort) >= 0
        and float(discount) >= 0
    ]
    if not pairs:
        return {
            "n_comparable": 0,
            "mean_fix_cost_usd": None,
            "mean_discount_cost_usd": None,
            "share_fix_cheaper": None,
            "break_even_mean_usd_per_effort_point": None,
        }
    effort = [item[0] for item in pairs]
    discount = [item[1] for item in pairs]
    break_even = [
        cost / points for points, cost in pairs if points > 0
    ]
    return {
        "n_comparable": len(pairs),
        "mean_fix_cost_usd": float(
            sum(effort) / len(effort) * dollars_per_effort_point
        ),
        "mean_discount_cost_usd": float(sum(discount) / len(discount)),
        "share_fix_cheaper": float(
            sum(points * dollars_per_effort_point < cost for points, cost in pairs)
            / len(pairs)
        ),
        "break_even_mean_usd_per_effort_point": (
            float(sum(break_even) / len(break_even)) if break_even else None
        ),
    }


def feature_bucket(feature: str) -> str | None:
    """Map a configured feature to its attribution bucket."""
    for group in ("PHOTO", "LISTING", "PRICE"):
        if feature in PROJECT_CONFIG.feature_groups[group]:
            return group.lower()
    return None


def reason_plain_text(reason: str) -> str:
    """Render the saved decision reason in plain language."""
    return {
        "NO_MODEL_GAP": "The model sees no gap versus comparable on-time cars.",
        "MODELS_DISAGREE": "RSF and Cox disagree about reaching the safety target.",
        "PARTIAL_FIX": "The best affordable action is partial; manager review is needed.",
        "CLOSING_FIX_WITHIN_BUDGET": "Both models meet the safety target within the effort budget.",
        "PRICE_LED_NO_NONPRICE_CLOSE": "The price bucket leads, with no qualifying non-price action.",
        "NO_FEASIBLE_NON_PRICE_FIX": "No non-price action reaches the safety target.",
        "EFFORT_ABOVE_BUDGET": "A closing action exists but exceeds the effort budget.",
        "SAVINGS_BELOW_MIN": "Available actions do not meet the minimum predicted savings.",
    }.get(reason, "Manager review is recommended.")


def plain_edit(edit: str) -> str:
    """Convert a stored edit into readable text without changing its meaning."""
    match = EDIT_PATTERN.fullmatch(edit)
    if not match:
        return edit
    feature, before, after = match.groups()

    def display_value(value: str) -> str:
        if value == "True":
            return "yes"
        if value == "False":
            return "no"
        number = float(value)
        if feature.endswith("_pct"):
            return f"{number:.1f}%"
        if number.is_integer():
            return str(int(number))
        return f"{number:.1f}"

    before = display_value(before)
    after = display_value(after)
    return f"{feature.replace('_', ' ')} {before} → {after}"


def project_path(relative_path: str) -> Path:
    """Resolve a figure path from the project root."""
    return PROJECT_ROOT / relative_path
