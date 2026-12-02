"""Kaplan-Meier group-gap summaries for synthetic and optional dealer data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _km_median(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    times = frame["days_on_lot"].to_numpy(dtype=float)
    events = frame["sold"].to_numpy(dtype=bool)
    at_risk = len(frame)
    survival = 1.0
    for day in np.unique(times):
        at_day = times == day
        deaths = int(np.sum(events & at_day))
        removed = int(at_day.sum())
        if deaths and at_risk:
            survival *= 1.0 - deaths / at_risk
            if survival <= 0.5:
                return float(day)
        at_risk -= removed
    return None


def _summarize(
    frame: pd.DataFrame,
    column: str,
    *,
    minimum_n: int = 1,
) -> list[dict[str, Any]]:
    return [
        {
            "group": str(group),
            "n": int(len(rows)),
            "km_median_days": _km_median(rows),
        }
        for group, rows in frame.groupby(column, sort=True, observed=True)
        if len(rows) >= minimum_n
    ]


def _gap(groups: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in groups if row["km_median_days"] is not None]
    if len(eligible) < 2:
        return {"gap_days": None, "minimum_group": None, "maximum_group": None}
    minimum = min(eligible, key=lambda row: row["km_median_days"])
    maximum = max(eligible, key=lambda row: row["km_median_days"])
    return {
        "gap_days": float(maximum["km_median_days"] - minimum["km_median_days"]),
        "minimum_group": minimum["group"],
        "maximum_group": maximum["group"],
    }


def compute_network_gaps(
    inventory: pd.DataFrame,
    price_position: pd.Series,
) -> dict[str, Any]:
    """Compute KM gaps; dealer summaries require at least 30 records per dealer."""
    if len(inventory) != len(price_position):
        raise ValueError("price_position must align row-for-row with inventory.")
    frame = inventory.copy()
    frame["price_position"] = price_position.to_numpy(dtype=float)
    frame["make_model"] = frame["make"].astype(str) + " / " + frame["model"].astype(str)
    frame["price_band"] = np.select(
        [frame["price_position"] <= -0.05, frame["price_position"] < 0.05],
        ["<= -5%", "-5% to +5%"],
        default=">= +5%",
    )
    region_groups = _summarize(frame, "region")
    make_model_groups = _summarize(frame, "make_model", minimum_n=30)
    price_groups = _summarize(frame, "price_band")
    if "dealer_id" in frame:
        dealer_groups = _summarize(frame, "dealer_id", minimum_n=30)
        dealer_summary = {
            **_gap(dealer_groups),
            "available": True,
            "minimum_group_size": 30,
            "groups": dealer_groups,
        }
    else:
        dealer_summary = {
            "gap_days": None,
            "available": False,
            "note": "no dealer dimension",
            "minimum_group_size": 30,
            "groups": [],
        }
    return {
        "label": "computed on synthetic data; not the slide's figures",
        "method": (
            "Kaplan-Meier on days_on_lot with sold as the event and unsold as "
            "right-censored; median is first time S(t) <= 0.5."
        ),
        "dealer_to_dealer": dealer_summary,
        "region_to_region": {**_gap(region_groups), "groups": region_groups},
        "make_model_groups_n_at_least_30": {
            **_gap(make_model_groups),
            "minimum_group_size": 30,
            "groups": make_model_groups,
        },
        "price_band": {
            **_gap(price_groups),
            "groups": price_groups,
            "definitions": {
                "<= -5%": "price_position <= -0.05",
                "-5% to +5%": "-0.05 < price_position < 0.05",
                ">= +5%": "price_position >= 0.05",
            },
        },
    }


def build_network_gaps(
    inventory_path: Path,
    crossfit_features_path: Path,
) -> dict[str, Any]:
    inventory = pd.read_parquet(inventory_path)
    features = pd.read_parquet(crossfit_features_path)[
        ["vin_id", "price_position"]
    ]
    frame = inventory.merge(
        features,
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    if frame["price_position"].isna().any():
        raise ValueError("Cross-fit price positions are required for network gaps.")
    return compute_network_gaps(
        frame.drop(columns="price_position"),
        frame["price_position"],
    )
