"""Adapters for source systems that do not keep the contract's tables directly.

``events_from_snapshots``
    Many DMS/listing systems keep only the *current* listing state. If a daily
    inventory snapshot is archived (one row per unit per day, end of day), the
    dated ``listing_events`` table can be rebuilt from it: the first snapshot
    gives ``LISTED``, and every later change of state gives a dated event
    (price -> ``PRICE_CHANGE``; photo fields -> ``PHOTOS_UPDATED``; fewer missing
    specs / higher completeness -> ``SPECS_UPDATED``; inspection report appears
    -> ``INSPECTION_ADDED``). Exits come from the deals table (``exits``), not
    from a unit disappearing, because a missing row cannot tell a retail sale
    from a wholesale or a data gap. With daily end-of-day snapshots the rebuilt
    events equal the true events (``tests/v2/test_v2_adapters.py``). With
    coarser snapshots, event dates are rounded up to the next snapshot.

``market_supply_from_inventory``
    When no external market feed is available, days' supply per region x
    segment is estimated from the dealer group's own data: units on the lot at
    the start of the day divided by the trailing ``window_days`` retail sales
    rate. Uses only events before each date. It describes the group's own
    stock, not the whole market, so it is a fallback: validate it against the
    detect backtest before relying on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATE = ("price_ask", "photo_count", "angle_coverage", "photo_quality_score", "background_clutter",
         "missing_specs_count", "spec_completeness_pct", "has_inspection_report")
PHOTO_FIELDS = ("photo_count", "angle_coverage", "photo_quality_score", "background_clutter")
EXIT_TYPES = ("SOLD_RETAIL", "WHOLESALED")


def events_from_snapshots(snapshots: pd.DataFrame, exits: pd.DataFrame | None = None,
                          listed: pd.DataFrame | None = None, *, tol: float = 1e-9) -> pd.DataFrame:
    """Rebuild contract ``listing_events`` from end-of-day listing snapshots.

    ``snapshots``: vehicle_id, list_date, snapshot_date and the STATE columns.
    ``exits``: optional vehicle_id, exit_date, exit_type (SOLD_RETAIL / WHOLESALED).
    ``listed``: optional vehicle_id, list_date and the STATE columns *at listing*
    (the DMS stock record). Needed for units that sell on the day they are
    listed, which no end-of-day snapshot ever shows, and for snapshots taken
    less often than daily.
    """
    need = {"vehicle_id", "list_date", "snapshot_date", *STATE}
    missing = need - set(snapshots.columns)
    if missing:
        raise ValueError(f"snapshots missing columns: {sorted(missing)}")
    s = snapshots.copy()
    if listed is not None and len(listed):
        first_rows = listed.assign(snapshot_date=listed["list_date"])[list(s.columns)]
        s = pd.concat([first_rows, s], ignore_index=True)
    s["snapshot_date"] = pd.to_datetime(s["snapshot_date"]).dt.normalize()
    s["list_date"] = pd.to_datetime(s["list_date"]).dt.normalize()
    s = s.sort_values(["vehicle_id", "snapshot_date"], kind="stable").drop_duplicates(["vehicle_id", "snapshot_date"],
                                                                                     keep="last")
    prev = s.groupby("vehicle_id")[list(STATE)].shift(1)
    first = prev["price_ask"].isna().to_numpy()

    def changed(cols) -> np.ndarray:
        out = np.zeros(len(s), bool)
        for c in cols:
            a, b = s[c].to_numpy(float), prev[c].to_numpy(float)
            out |= np.abs(a - b) > tol
        return out & ~first

    kinds = {
        "PRICE_CHANGE": changed(("price_ask",)),
        "PHOTOS_UPDATED": changed(PHOTO_FIELDS),
        "SPECS_UPDATED": ((s["missing_specs_count"].to_numpy(float) < prev["missing_specs_count"].to_numpy(float))
                          | (s["spec_completeness_pct"].to_numpy(float) > prev["spec_completeness_pct"].to_numpy(float) + tol))
                         & ~first,
        "INSPECTION_ADDED": (s["has_inspection_report"].astype(bool).to_numpy()
                             & ~prev["has_inspection_report"].fillna(True).astype(bool).to_numpy()) & ~first,
    }
    frames = []
    lst = s[first].copy()
    lst["event_type"] = "LISTED"
    lst["event_date"] = lst["list_date"]
    frames.append(lst)
    for k, m in kinds.items():
        f = s[m].copy()
        f["event_type"] = k
        f["event_date"] = f["snapshot_date"]
        frames.append(f)
    if exits is not None and len(exits):
        e = exits.copy()
        e["exit_date"] = pd.to_datetime(e["exit_date"]).dt.normalize()
        if not e["exit_type"].isin(EXIT_TYPES).all():
            raise ValueError("exit_type must be SOLD_RETAIL or WHOLESALED")
        last = s.sort_values("snapshot_date").groupby("vehicle_id").tail(1)
        e = e.merge(last.drop(columns=["snapshot_date"]), on="vehicle_id", how="inner")
        e["event_type"] = e["exit_type"]
        e["event_date"] = e["exit_date"]
        frames.append(e)
    ev = pd.concat(frames, ignore_index=True)
    ev["day_on_lot"] = np.where(ev["event_type"] == "LISTED", 0, (ev["event_date"] - ev["list_date"]).dt.days + 1)
    order = {k: i for i, k in enumerate(("LISTED", "PRICE_CHANGE", "PHOTOS_UPDATED", "SPECS_UPDATED",
                                         "INSPECTION_ADDED", "SOLD_RETAIL", "WHOLESALED"))}
    ev["_o"] = ev["event_type"].map(order)
    ev = ev.sort_values(["vehicle_id", "event_date", "_o"], kind="stable")
    cols = ["vehicle_id", "day_on_lot", "event_type", *STATE, "event_date"]
    ev = ev[cols].reset_index(drop=True)
    ev["has_inspection_report"] = ev["has_inspection_report"].astype(bool)
    for c in ("photo_count", "angle_coverage", "missing_specs_count"):
        ev[c] = ev[c].round().astype(int)
    ev["event_type"] = pd.Categorical(ev["event_type"], categories=list(order))
    return ev


def snapshots_from_events(vehicles: pd.DataFrame, listing_events: pd.DataFrame, dates) -> pd.DataFrame:
    """End-of-day listing state of every unit on the lot on each date (inverse of the adapter; for tests and demos)."""
    ev = listing_events[~listing_events["event_type"].isin(EXIT_TYPES)].sort_values(["event_date"], kind="stable")
    ex = listing_events[listing_events["event_type"].isin(EXIT_TYPES)].drop_duplicates("vehicle_id")
    exit_date = ex.set_index("vehicle_id")["event_date"]
    out = []
    for d in pd.to_datetime(list(dates)):
        cur = ev[ev["event_date"] <= d].groupby("vehicle_id").tail(1)
        x = exit_date.reindex(cur["vehicle_id"]).to_numpy()
        on = pd.isna(x) | (x > d)
        cur = cur[on].assign(snapshot_date=d)
        out.append(cur)
    snap = pd.concat(out, ignore_index=True)
    snap = snap.merge(vehicles[["vehicle_id", "list_date"]], on="vehicle_id", how="left")
    return snap[["vehicle_id", "list_date", "snapshot_date", *STATE]]


def market_supply_from_inventory(vehicles: pd.DataFrame, listing_events: pd.DataFrame, dates,
                                 *, window_days: int = 30, prior_rate: float = 0.5) -> pd.DataFrame:
    """Fallback ``market_supply``: own on-lot units / trailing daily retail sales rate, per region x segment.

    Only events before each date are used. ``prior_rate`` (sales per day) keeps
    the ratio finite for thin cells; the result is clipped to the contract range.
    """
    v = vehicles[["vehicle_id", "region", "segment", "list_date"]].copy()
    v["list_date"] = pd.to_datetime(v["list_date"])
    ex = listing_events[listing_events["event_type"].isin(EXIT_TYPES)].drop_duplicates("vehicle_id")
    v = v.merge(ex[["vehicle_id", "event_type", "event_date"]], on="vehicle_id", how="left")
    rows = []
    for d in pd.to_datetime(list(dates)):
        on = (v["list_date"] < d) & (v["event_date"].isna() | (v["event_date"] >= d))
        sold = (v["event_type"] == "SOLD_RETAIL") & (v["event_date"] < d) & (v["event_date"] >= d - pd.Timedelta(days=window_days))
        g = pd.DataFrame({"region": v["region"], "segment": v["segment"], "on": on, "sold": sold}) \
            .groupby(["region", "segment"])[["on", "sold"]].sum().reset_index()
        rate = (g["sold"] + prior_rate * window_days / 30) / window_days
        g["market_days_supply"] = np.clip(g["on"] / rate, 1.0, 1000.0)
        g["date"] = d
        rows.append(g[["date", "region", "segment", "market_days_supply"]])
    return pd.concat(rows, ignore_index=True)
