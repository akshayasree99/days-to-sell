"""Immutable-field matching for on-time sold reference vehicles."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.config import T_NORMAL_DAYS

LOGGER = logging.getLogger(__name__)
MATCH_FIELDS = ("make", "model", "trim")
DISTANCE_FIELDS = ("age_months", "mileage")
TIE_BREAK_FIELDS = ("region", "season")
PEER_FIELDS = (*MATCH_FIELDS, *DISTANCE_FIELDS, *TIE_BREAK_FIELDS)


@dataclass(frozen=True)
class PeerSelection:
    """Selected peers plus the fallback decision needed for auditing."""

    stalled_vin: str
    best_ref: pd.Series | None
    peers: pd.DataFrame
    used_fallback: bool
    fallback_reason: str | None


class PeerSelector:
    """Select sold-on-time peers using immutable vehicle attributes only."""

    def __init__(
        self,
        inventory: pd.DataFrame,
        k: int = 5,
        target_days: float = T_NORMAL_DAYS,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least one.")
        missing = [column for column in (*PEER_FIELDS, "vin_id", "sold", "days_on_lot") if column not in inventory]
        if missing:
            raise ValueError("Inventory is missing peer fields: " + ", ".join(sorted(set(missing))))
        if inventory["vin_id"].duplicated().any():
            raise ValueError("Peer matching requires unique VINs.")
        if target_days <= 0:
            raise ValueError("target_days must be positive.")
        self.k = int(k)
        self.target_days = float(target_days)
        self.on_time_sold = inventory.loc[
            inventory["sold"].astype(bool)
            & (inventory["days_on_lot"].astype(float) <= self.target_days)
        ].copy()
        if self.on_time_sold.empty:
            raise ValueError(
                f"No sold-on-time peer candidates exist at {self.target_days:g} days."
            )
        self.scales = {
            field: max(float(inventory[field].astype(float).std(ddof=0)), 1.0)
            for field in DISTANCE_FIELDS
        }

    def select(self, stalled_car: pd.Series | pd.DataFrame) -> PeerSelection:
        """Return the nearest k exact-trim peers, with a make/model fallback."""
        if isinstance(stalled_car, pd.DataFrame):
            if len(stalled_car) != 1:
                raise ValueError("select expects exactly one stalled-car row.")
            car = stalled_car.iloc[0]
        elif isinstance(stalled_car, pd.Series):
            car = stalled_car
        else:
            raise TypeError("stalled_car must be a pandas Series or one-row DataFrame.")
        required = (*PEER_FIELDS, "vin_id")
        missing = [column for column in required if column not in car.index]
        if missing:
            raise ValueError("Stalled row is missing peer fields: " + ", ".join(missing))
        if bool(car.get("sold", False)):
            raise ValueError("Only unsold cars can be explained with on-time peers.")

        candidates = self.on_time_sold.loc[
            (self.on_time_sold["make"] == car["make"])
            & (self.on_time_sold["model"] == car["model"])
            & (self.on_time_sold["trim"] == car["trim"])
            & (self.on_time_sold["vin_id"].astype(str) != str(car["vin_id"]))
        ].copy()
        used_fallback = len(candidates) < self.k
        fallback_reason = None
        if used_fallback:
            fallback_reason = (
                f"Only {len(candidates)} exact make/model/trim peers were found; "
                "expanded candidates to the same make/model."
            )
            LOGGER.warning("%s VIN %s: %s", fallback_reason, car["vin_id"], "using make/model fallback")
            candidates = self.on_time_sold.loc[
                (self.on_time_sold["make"] == car["make"])
                & (self.on_time_sold["model"] == car["model"])
                & (self.on_time_sold["vin_id"].astype(str) != str(car["vin_id"]))
            ].copy()
            if len(candidates) < self.k:
                fallback_reason += (
                    f" Only {len(candidates)} on-time make/model peers are available."
                )
                LOGGER.warning("Insufficient peer count for VIN %s: %s", car["vin_id"], fallback_reason)
        if candidates.empty:
            return PeerSelection(
                stalled_vin=str(car["vin_id"]),
                best_ref=None,
                peers=candidates.assign(peer_distance=pd.Series(dtype=float)),
                used_fallback=used_fallback,
                fallback_reason=fallback_reason or "No same make/model on-time peers exist.",
            )

        age_distance = (
            candidates["age_months"].to_numpy(dtype=float)
            - float(car["age_months"])
        ) / self.scales["age_months"]
        mileage_distance = (
            candidates["mileage"].to_numpy(dtype=float)
            - float(car["mileage"])
        ) / self.scales["mileage"]
        candidates["peer_distance"] = np.hypot(age_distance, mileage_distance)
        candidates["same_region"] = candidates["region"].astype(str).eq(str(car["region"]))
        candidates["same_season"] = candidates["season"].astype(str).eq(str(car["season"]))
        candidates = candidates.sort_values(
            ["peer_distance", "same_region", "same_season", "vin_id"],
            ascending=[True, False, False, True],
            kind="stable",
        ).head(self.k).reset_index(drop=True)
        return PeerSelection(
            stalled_vin=str(car["vin_id"]),
            best_ref=candidates.iloc[0].copy(),
            peers=candidates,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )


def select_peers(
    stalled_car: pd.Series | pd.DataFrame,
    inventory: pd.DataFrame,
    k: int = 5,
    target_days: float = T_NORMAL_DAYS,
) -> PeerSelection:
    """Convenience API exposing both the best reference and the peer set."""
    return PeerSelector(inventory, k=k, target_days=target_days).select(stalled_car)
