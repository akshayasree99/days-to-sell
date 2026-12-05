"""Dealer task catalogue.

v1 searched over *feature deltas* (+0.1 photo quality, +1 angle ...). Those
are not things a lot manager can assign. v2 recommends *tasks*, each with a
cost and a deterministic, documented effect on the listing:

* RESHOOT_PHOTOS         8 angles, >= 24 photos, quality at the dealer's standard, clean background
* COMPLETE_SPECS         no missing specification fields
* ADD_INSPECTION_REPORT  attach a multipoint inspection report

Price changes are never recommended automatically. ``PRICE_DROP`` is
estimated the same way, but only as information for a manager's review.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TASKS = ("RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT")
INFO_ONLY = ("PRICE_DROP",)
EVENT_OF = {"RESHOOT_PHOTOS": "PHOTOS_UPDATED", "COMPLETE_SPECS": "SPECS_UPDATED",
            "ADD_INSPECTION_REPORT": "INSPECTION_ADDED", "PRICE_DROP": "PRICE_CHANGE"}
PHOTO_STANDARD = {"angle_coverage": 8, "photo_count": 24, "photo_quality_score": 0.80, "background_clutter": 0.20}


def applicable(state: pd.DataFrame, action: str, reshot: np.ndarray | None = None) -> np.ndarray:
    """Whether the task can change anything for each unit today."""
    if action == "RESHOOT_PHOTOS":
        below = ((state["angle_coverage"] < PHOTO_STANDARD["angle_coverage"])
                 | (state["photo_count"] < PHOTO_STANDARD["photo_count"])
                 | (state["photo_quality_score"] < PHOTO_STANDARD["photo_quality_score"])).to_numpy()
        return below if reshot is None else below & ~np.asarray(reshot, bool)
    if action == "COMPLETE_SPECS":
        return (state["missing_specs_count"] > 0).to_numpy()
    if action == "ADD_INSPECTION_REPORT":
        return (state["has_inspection_report"] < 0.5).to_numpy()
    if action == "PRICE_DROP":
        return np.ones(len(state), bool)
    raise ValueError(f"unknown action {action}")


def overrides(state: pd.DataFrame, action: str) -> dict[str, np.ndarray]:
    """Listing state after the task (for the structural model's what-if curve)."""
    if action == "RESHOOT_PHOTOS":
        return {"angle_coverage": np.full(len(state), PHOTO_STANDARD["angle_coverage"]),
                "photo_count": np.maximum(state["photo_count"].to_numpy(), PHOTO_STANDARD["photo_count"]),
                "photo_quality_score": np.maximum(state["photo_quality_score"].to_numpy(), PHOTO_STANDARD["photo_quality_score"]),
                "background_clutter": np.minimum(state["background_clutter"].to_numpy(), PHOTO_STANDARD["background_clutter"])}
    if action == "COMPLETE_SPECS":
        return {"missing_specs_count": np.zeros(len(state)),
                "spec_completeness_pct": np.maximum(state["spec_completeness_pct"].to_numpy(), 98.0)}
    if action == "ADD_INSPECTION_REPORT":
        return {"has_inspection_report": np.ones(len(state))}
    raise ValueError(f"no structural override for {action}")
