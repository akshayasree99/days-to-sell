"""Data contract for the v2 input tables and their loader.

The same contract applies to synthetic tables (``dts.sim``) and to a real
DMS/CRM extract mapped onto these names. ``validate_tables`` raises
``ContractError`` with the table, column and a count of offending rows; it
never echoes row values (they may be dealer-confidential).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "v2" / "raw"
TABLES = ("dealers", "vehicles", "listing_events", "engagement_weekly", "market_supply")

CONTRACT: dict[str, dict[str, str]] = {
    "dealers": {"dealer_id": "str", "region": "str", "size_tier": "str", "aged_limit_days": "int"},
    "vehicles": {"vehicle_id": "str", "dealer_id": "str", "region": "str", "make": "str", "model": "str",
                 "trim": "str", "segment": "str", "age_months": "int", "mileage": "int",
                 "has_warranty_info": "bool", "brightness": "float", "list_date": "datetime"},
    "listing_events": {"vehicle_id": "str", "day_on_lot": "int", "event_type": "category",
                       "price_ask": "float", "photo_count": "int", "angle_coverage": "int",
                       "photo_quality_score": "float", "background_clutter": "float",
                       "missing_specs_count": "int", "spec_completeness_pct": "float",
                       "has_inspection_report": "bool", "event_date": "datetime"},
    "engagement_weekly": {"vehicle_id": "str", "week_on_lot": "int", "leads": "int", "week_end_date": "datetime"},
    "market_supply": {"date": "datetime", "region": "str", "segment": "str", "market_days_supply": "float"},
}
RANGES = {
    ("listing_events", "price_ask"): (500.0, 500_000.0),
    ("listing_events", "photo_count"): (0, 200),
    ("listing_events", "angle_coverage"): (0, 8),
    ("listing_events", "photo_quality_score"): (0.0, 1.0),
    ("listing_events", "background_clutter"): (0.0, 1.0),
    ("listing_events", "missing_specs_count"): (0, 50),
    ("listing_events", "spec_completeness_pct"): (0.0, 100.0),
    ("vehicles", "age_months"): (0, 600),
    ("vehicles", "mileage"): (0, 1_000_000),
    ("vehicles", "brightness"): (0.0, 1.0),
    ("engagement_weekly", "leads"): (0, 100_000),
    ("market_supply", "market_days_supply"): (1.0, 1000.0),
    ("dealers", "aged_limit_days"): (14, 365),
}
EVENT_TYPES = ("LISTED", "PRICE_CHANGE", "PHOTOS_UPDATED", "SPECS_UPDATED", "INSPECTION_ADDED",
               "SOLD_RETAIL", "WHOLESALED")


class ContractError(ValueError):
    pass


def validate_tables(tables: dict[str, pd.DataFrame]) -> None:
    for name, cols in CONTRACT.items():
        if name not in tables:
            raise ContractError(f"missing table '{name}'")
        df = tables[name]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ContractError(f"{name}: missing columns {missing}")
        for c, kind in cols.items():
            nulls = int(df[c].isna().sum())
            if nulls:
                raise ContractError(f"{name}.{c}: {nulls} null value(s)")
            if kind == "datetime" and not pd.api.types.is_datetime64_any_dtype(df[c]):
                raise ContractError(f"{name}.{c}: must be datetime")
            if kind in ("int", "float") and not pd.api.types.is_numeric_dtype(df[c]):
                raise ContractError(f"{name}.{c}: must be numeric")
        for (tname, c), (lo, hi) in RANGES.items():
            if tname == name:
                bad = int(((df[c] < lo) | (df[c] > hi)).sum())
                if bad:
                    raise ContractError(f"{name}.{c}: {bad} value(s) outside [{lo}, {hi}]")
    v, ev = tables["vehicles"], tables["listing_events"]
    if v["vehicle_id"].duplicated().any():
        raise ContractError(f"vehicles.vehicle_id: {int(v['vehicle_id'].duplicated().sum())} duplicate id(s)")
    unknown = ~ev["event_type"].astype(str).isin(EVENT_TYPES)
    if unknown.any():
        raise ContractError(f"listing_events.event_type: {int(unknown.sum())} unknown type(s)")
    listed = ev[ev["event_type"].astype(str) == "LISTED"]["vehicle_id"]
    if listed.duplicated().any() or not v["vehicle_id"].isin(listed).all():
        raise ContractError("listing_events: every vehicle needs exactly one LISTED event")
    exits = ev[ev["event_type"].astype(str).isin(["SOLD_RETAIL", "WHOLESALED"])]["vehicle_id"]
    if exits.duplicated().any():
        raise ContractError(f"listing_events: {int(exits.duplicated().sum())} vehicle(s) with more than one exit; "
                            "merge relistings within 7 days into one stock unit before loading")
    orphan = ~ev["vehicle_id"].isin(v["vehicle_id"])
    if orphan.any():
        raise ContractError(f"listing_events: {int(orphan.sum())} event(s) for unknown vehicles")
    first = ev.merge(v[["vehicle_id", "list_date"]], on="vehicle_id")
    early = int((first["event_date"] < first["list_date"]).sum())
    if early:
        raise ContractError(f"listing_events: {early} event(s) dated before the list date")
    if not v["dealer_id"].isin(tables["dealers"]["dealer_id"]).all():
        raise ContractError("vehicles.dealer_id: unknown dealer(s)")


def load_tables(raw_dir: Path = RAW_DIR, validate: bool = True) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in TABLES:
        path = Path(raw_dir) / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `python -m dts.sim.simulator` or load a real extract")
        tables[name] = pd.read_parquet(path)
    for name in ("vehicles", "dealers"):
        for c in tables[name].columns:
            if tables[name][c].dtype == object or str(tables[name][c].dtype).startswith("string"):
                tables[name][c] = tables[name][c].astype(str)
    if validate:
        validate_tables(tables)
    return tables


def fingerprint(tables: dict[str, pd.DataFrame]) -> str:
    import hashlib

    h = hashlib.sha256()
    for name in TABLES:
        df = tables[name]
        h.update(name.encode())
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


__all__ = ["CONTRACT", "ContractError", "fingerprint", "load_tables", "validate_tables", "np"]
