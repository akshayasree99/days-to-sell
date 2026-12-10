"""Multi-dealer, event-level used-vehicle inventory simulator.

    python -m dts.sim.simulator                     # writes data/v2/raw and data/v2/truth

What it produces (observed tables, written to ``data/v2/raw``):

* ``dealers``            dealer_id, region, size tier, wholesale age limit (policy, known to the dealer)
* ``vehicles``           one row per stock unit: vehicle facts and the listing as first published
* ``listing_events``     LISTED, PRICE_CHANGE, PHOTOS_UPDATED, SPECS_UPDATED, INSPECTION_ADDED,
                         SOLD_RETAIL, WHOLESALED, each with the new values; nothing after the snapshot
* ``engagement_weekly``  leads per vehicle per completed week on lot
* ``market_supply``      daily market days' supply per (region, segment): an exogenous feed

Ground truth (``data/v2/truth``, never read by the product code): dealer latent
traits, per-vehicle frailty and true fair price, latent exit times past the
snapshot, and the random draws needed to replay any vehicle (common random
numbers). ``dts.sim.oracle`` uses them to score decisions against the truth.

Design choices that make the data hard in the ways real DMS data is hard:
dealers differ (frailty, merchandising skill, pricing, aged-unit policy); the
listing changes while the car is on the lot; dealers act *because* a car is
slow (confounding); aged units are wholesaled (a competing exit that ends
retail follow-up); demand drifts by segment near the snapshot; and the market
supply feed moves sale rates.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config
from dts.sim import world as W

RAW_DIR = PROJECT_ROOT / "data" / "v2" / "raw"
TRUTH_DIR = PROJECT_ROOT / "data" / "v2" / "truth"
ACTION_KEYS = ("RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT", "PRICE_DROP")
DELAYED_ACTIONS = {"RESHOOT_PHOTOS": "PHOTOS_UPDATED", "COMPLETE_SPECS": "SPECS_UPDATED",
                   "ADD_INSPECTION_REPORT": "INSPECTION_ADDED"}
EVENT_TYPES = ("LISTED", "PRICE_CHANGE", "PHOTOS_UPDATED", "SPECS_UPDATED", "INSPECTION_ADDED",
               "SOLD_RETAIL", "WHOLESALED")
STATE_COLUMNS = ("price_ask", "photo_count", "angle_coverage", "photo_quality_score",
                 "background_clutter", "missing_specs_count", "spec_completeness_pct",
                 "has_inspection_report")


@dataclass
class World:
    start: pd.Timestamp
    snapshot: pd.Timestamp
    dealers: pd.DataFrame          # observed + latent dealer columns
    vehicles: pd.DataFrame         # static + initial listing + latent columns
    supply: np.ndarray             # [day, region, segment]
    draws: dict[str, np.ndarray]   # common random numbers
    max_days: int


def _make_dealers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    regions = np.array(W.REGIONS)[rng.integers(0, len(W.REGIONS), n)]
    size = rng.lognormal(0.0, 0.35, n)
    return pd.DataFrame({
        "dealer_id": [f"D{i:03d}" for i in range(1, n + 1)],
        "region": regions,
        "size_tier": np.where(size > 1.25, "large", np.where(size < 0.8, "small", "medium")),
        "aged_limit_days": rng.choice([60, 75, 90], n, p=[0.3, 0.4, 0.3]),
        # latent (truth only)
        "arrival_multiplier": size,
        "demand_frailty": rng.normal(0.0, W.DEALER_FRAILTY_SD, n),
        "merch_skill": rng.beta(2.0, 2.0, n),
        "markup_mean": rng.normal(0.01, 0.035, n),
        "reshoot_intercept": rng.normal(-4.1, 0.6, n),
        "specs_intercept": rng.normal(-3.4, 0.6, n),
        "inspection_intercept": rng.normal(-4.0, 0.6, n),
        "scheduled_drop_prob": rng.uniform(0.2, 0.6, n),
        "drop_size_mean": rng.uniform(0.02, 0.045, n),
        "wholesale_at_limit_prob": rng.uniform(0.7, 0.95, n),
    })


def _make_supply(rng: np.random.Generator, n_days: int, snapshot_idx: int) -> np.ndarray:
    supply = np.empty((n_days, len(W.REGIONS), len(W.SEGMENTS)))
    level = np.log(45.0) + rng.normal(0, 0.1, (len(W.REGIONS), len(W.SEGMENTS)))
    for d in range(n_days):
        shock = rng.normal(0, 0.025, level.shape)
        level = np.log(45.0) + 0.985 * (level - np.log(45.0)) + shock
        trend = np.zeros_like(level)
        ramp = np.clip(1 - (snapshot_idx - d) / W.TREND_DAYS, 0, 1)
        trend[:, W.SEGMENTS.index("truck")] = 0.25 * ramp       # truck supply builds as demand softens
        supply[d] = np.exp(level + trend)
    return supply


def build_world(cfg=None, *, seed: int | None = None, arrivals_scale: float = 1.0) -> World:
    cfg = cfg or load_config()
    seed = int(cfg.get("simulation", "seed") if seed is None else seed)
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(cfg.get("simulation", "start_date"))
    snapshot = pd.Timestamp(cfg.get("simulation", "snapshot_date"))
    max_days = int(cfg.get("simulation", "max_days_on_lot"))
    n_window = (snapshot - start).days + 1
    n_days = n_window + max_days + 30

    dealers = _make_dealers(rng, int(cfg.get("simulation", "n_dealers")))
    supply = _make_supply(rng, n_days, n_window - 1)

    lam = float(cfg.get("simulation", "mean_daily_arrivals_per_dealer")) * arrivals_scale
    counts = rng.poisson(lam * dealers["arrival_multiplier"].to_numpy()[:, None], (len(dealers), n_window))
    d_idx, day_idx = np.nonzero(counts)
    reps = counts[d_idx, day_idx]
    dealer_of = np.repeat(d_idx, reps)
    list_day = np.repeat(day_idx, reps)
    n = len(dealer_of)
    dl = dealers.iloc[dealer_of].reset_index(drop=True)
    skill = dl["merch_skill"].to_numpy()

    makes = np.array(list(W.MAKE_MODELS))[rng.integers(0, len(W.MAKE_MODELS), n)]
    models = np.array([W.MAKE_MODELS[m][rng.integers(0, 3)] for m in makes])
    trims = rng.choice(tuple(W.TRIM_MULTIPLIER), n, p=(0.45, 0.30, 0.25))
    age_months = rng.integers(6, 145, n)
    mileage = np.maximum(500, (age_months * np.clip(rng.normal(1050, 220, n), 450, 1700)
                               + rng.normal(0, 2500, n)).astype(int))
    fair = W.fair_price(makes, models, trims, age_months, mileage)
    markup = np.clip(dl["markup_mean"].to_numpy() + rng.normal(0, 0.06, n), -0.18, 0.25)
    price = np.round(fair * (1 + markup), 2)
    photo_count = np.clip(np.round(8 + 18 * skill + rng.normal(0, 4, n)), 3, 40).astype(int)
    angles = rng.binomial(8, np.clip(0.3 + 0.55 * skill, 0, 1))
    quality = rng.beta(1.6 + 4.0 * skill, 2.4)
    missing = rng.binomial(10, np.clip(0.38 - 0.28 * skill, 0.02, 1))
    completeness = np.clip(100 - 8.5 * missing + rng.normal(0, 5, n), 0, 100)
    inspection = rng.random(n) < 0.12 + 0.35 * skill
    warranty = rng.random(n) < 0.22 + 0.35 * (age_months < 48)
    brightness = rng.beta(4.0 + 2 * skill, 3.0)
    clutter = rng.beta(2.0, 4.0 + 3 * skill)

    order = np.lexsort((dealer_of, list_day))
    vehicles = pd.DataFrame({
        "vehicle_id": "",
        "dealer_id": dl["dealer_id"].to_numpy(),
        "region": dl["region"].to_numpy(),
        "make": makes, "model": models, "trim": trims,
        "segment": [W.SEGMENT[m] for m in models],
        "age_months": age_months, "mileage": mileage,
        "list_day": list_day,
        "price_ask": price,
        "photo_count": photo_count, "angle_coverage": angles,
        "photo_quality_score": quality, "brightness": brightness, "background_clutter": clutter,
        "missing_specs_count": missing, "spec_completeness_pct": completeness,
        "has_inspection_report": inspection, "has_warranty_info": warranty,
        # latent
        "fair_price_true": fair,
        "frailty": rng.normal(0, W.VEHICLE_FRAILTY_SD, n),
        "exit_budget": rng.exponential(1.0, n),
    }).iloc[order].reset_index(drop=True)
    vehicles["vehicle_id"] = [f"V{i:07d}" for i in range(1, n + 1)]
    weeks = max_days // 7 + 2
    draws = {
        "leads_u": rng.random((n, weeks)),
        "action_u": rng.random((n, weeks, len(ACTION_KEYS))),
        "drop_size_u": rng.random((n, weeks)),
        "reshoot_quality_noise": rng.normal(0, 0.05, n),
        "wholesale_u": rng.random(n),
    }
    # Separate stream so adding it leaves every other draw (and so earlier worlds) unchanged.
    draws["action_delay_u"] = np.random.default_rng([seed, 7]).random((n, weeks, 3))
    for key, arr in draws.items():
        draws[key] = arr[order]
    return World(start, snapshot, dealers, vehicles, supply, draws, max_days)


def simulate(world: World, *, record: bool = True, start_state: dict | None = None,
             rows: np.ndarray | None = None, from_day: int = 0, freeze_actions: bool = False,
             horizon_days: int | None = None) -> dict:
    """Run listing trajectories day by day.

    With ``rows``/``start_state``/``from_day`` the run starts mid-listing for a
    subset of vehicles (used by the oracle). Returns exit day/type per vehicle
    and, when ``record``, the observed event and engagement logs.
    """
    v = world.vehicles if rows is None else world.vehicles.iloc[rows].reset_index(drop=True)
    idx = np.arange(len(world.vehicles)) if rows is None else np.asarray(rows)
    n = len(v)
    dealer_pos = world.dealers.set_index("dealer_id").index.get_indexer(v["dealer_id"])
    dl = world.dealers.iloc[dealer_pos].reset_index(drop=True)
    seg = v["segment"].to_numpy()
    seg_i = np.array([W.SEGMENTS.index(s) for s in seg])
    reg_i = np.array([W.REGIONS.index(r) for r in v["region"]])
    fair = v["fair_price_true"].to_numpy()
    snapshot_idx = (world.snapshot - world.start).days
    s = {c: v[c].to_numpy().copy() for c in STATE_COLUMNS}
    s["has_inspection_report"] = s["has_inspection_report"].astype(bool)
    reshot = np.zeros(n, bool)
    cumhaz = np.zeros(n)
    pending = {a: np.full(n, -1) for a in DELAYED_ACTIONS}     # lot day on which a decided task is carried out
    if start_state is not None:
        for c, val in start_state.items():
            if c in s:
                s[c] = np.asarray(val).copy()
        reshot = np.asarray(start_state.get("reshot", reshot)).astype(bool).copy()
        cumhaz = np.asarray(start_state.get("cumhaz", cumhaz), dtype=float).copy()
    exit_day = np.full(n, -1)
    exit_type = np.full(n, "", dtype=object)
    events: list[tuple] = []
    engagement: list[tuple] = []
    list_day = v["list_day"].to_numpy()
    budget = v["exit_budget"].to_numpy()
    static = dict(segment=seg, has_warranty=v["has_warranty_info"].to_numpy(),
                  age_months=v["age_months"].to_numpy(), mileage=v["mileage"].to_numpy())
    older = W.is_older_vehicle(static["age_months"], static["mileage"])
    aged_limit = dl["aged_limit_days"].to_numpy()
    last_day = world.max_days if horizon_days is None else from_day + horizon_days
    obs_end = snapshot_idx

    doy_table = (world.start + pd.to_timedelta(np.arange(len(world.supply)), unit="D")).day_of_year.to_numpy()

    def log_mult(cal: np.ndarray) -> np.ndarray:
        doy = doy_table[np.minimum(cal, len(doy_table) - 1)]
        return (W.listing_log_multiplier(
                    true_price_position=s["price_ask"] / fair - 1, photo_quality=s["photo_quality_score"],
                    angle_coverage=s["angle_coverage"], photo_count=s["photo_count"],
                    missing_specs=s["missing_specs_count"], has_inspection=s["has_inspection_report"],
                    clutter=s["background_clutter"], **static)
                + W.season_effect(doy) + W.segment_trend(seg, snapshot_idx - cal)
                + W.supply_effect(world.supply[np.minimum(cal, len(world.supply) - 1), reg_i, seg_i])
                + dl["demand_frailty"].to_numpy() + v["frailty"].to_numpy())

    if record and start_state is None:
        for i in range(n):
            if list_day[i] <= obs_end:
                events.append((v.at[i, "vehicle_id"], int(list_day[i]), 0, "LISTED",
                               *[s[c][i] for c in STATE_COLUMNS]))

    for k in range(from_day + 1, last_day + 1):
        active = exit_day < 0
        if not active.any():
            break
        cal = list_day + k - 1
        lm = log_mult(cal)
        dh = (W.baseline_cumhaz(k) - W.baseline_cumhaz(k - 1)) * np.exp(lm)
        cumhaz = np.where(active, cumhaz + dh, cumhaz)
        sold = active & (cumhaz >= budget)
        exit_day[sold] = k
        exit_type[sold] = "SOLD_RETAIL"
        active &= ~sold
        whole = active & (((k == aged_limit) & (world.draws["wholesale_u"][idx] < dl["wholesale_at_limit_prob"].to_numpy()))
                          | (k >= aged_limit + 21) | (k >= world.max_days))
        exit_day[whole] = k
        exit_type[whole] = "WHOLESALED"
        active &= ~whole
        if record:
            for i in np.flatnonzero(sold | whole):
                if cal[i] <= obs_end:
                    events.append((v.at[i, "vehicle_id"], int(cal[i]), k, exit_type[i],
                                   *[s[c][i] for c in STATE_COLUMNS]))
        for a, ev in DELAYED_ACTIONS.items():                      # tasks decided earlier, done today
            due = active & (pending[a] == k)
            if due.any():
                if a == "RESHOOT_PHOTOS":
                    apply_action(s, a, due, skill=dl["merch_skill"].to_numpy(),
                                 noise=world.draws["reshoot_quality_noise"][idx])
                else:
                    apply_action(s, a, due)
                if record:
                    for i in np.flatnonzero(due & (cal <= obs_end)):
                        events.append((v.at[i, "vehicle_id"], int(cal[i]), k, ev, *[s[c][i] for c in STATE_COLUMNS]))
            pending[a][pending[a] <= k] = -1
        if k % 7:
            continue
        week = k // 7
        if week >= world.draws["leads_u"].shape[1]:
            continue
        leads = _poisson_ppf(world.draws["leads_u"][idx, week - 1], W.expected_leads(lm))
        if record:
            for i in np.flatnonzero(active & (cal <= obs_end)):
                engagement.append((v.at[i, "vehicle_id"], week, int(cal[i]), int(leads[i])))
        if freeze_actions:
            continue
        z = W.leads_z(leads)
        if W.POLICY_HIDDEN_FRAILTY:
            # Hidden confounding (stress scenario): low unobserved demand -> more actions.
            z = z - W.POLICY_HIDDEN_FRAILTY * v["frailty"].to_numpy() / W.VEHICLE_FRAILTY_SD
        u = world.draws["action_u"][idx, week - 1]
        p = W.POLICY
        logit_r = dl["reshoot_intercept"].to_numpy() + p["RESHOOT_PHOTOS"]["poor_quality"] * (s["photo_quality_score"] < 0.55) \
            + p["RESHOOT_PHOTOS"]["age_week"] * week + p["RESHOOT_PHOTOS"]["leads_z"] * z
        free = {a: pending[a] < 0 for a in DELAYED_ACTIONS}
        do_r = active & ~reshot & free["RESHOOT_PHOTOS"] & (u[:, 0] < _sigmoid(logit_r))
        logit_s = dl["specs_intercept"].to_numpy() + p["COMPLETE_SPECS"]["missing"] * s["missing_specs_count"] \
            + p["COMPLETE_SPECS"]["age_week"] * week + p["COMPLETE_SPECS"]["leads_z"] * z
        do_s = active & free["COMPLETE_SPECS"] & (s["missing_specs_count"] > 0) & (u[:, 1] < _sigmoid(logit_s))
        logit_i = dl["inspection_intercept"].to_numpy() + p["ADD_INSPECTION_REPORT"]["older"] * older \
            + p["ADD_INSPECTION_REPORT"]["age_week"] * week + p["ADD_INSPECTION_REPORT"]["leads_z"] * z
        do_i = active & free["ADD_INSPECTION_REPORT"] & ~s["has_inspection_report"] & (u[:, 2] < _sigmoid(logit_i))
        sched = np.isin(week, W.SCHEDULED_DROP_WEEKS) & (u[:, 3] < dl["scheduled_drop_prob"].to_numpy())
        react = u[:, 3] > 1 - _sigmoid(p["PRICE_DROP_REACTIVE"]["intercept"] + p["PRICE_DROP_REACTIVE"]["age_week"] * week
                                       + p["PRICE_DROP_REACTIVE"]["leads_z"] * z)
        do_p = active & (sched | react)
        # Decided today; carried out today (delay 0) or on a later day (pending).
        delay = np.floor(world.draws["action_delay_u"][idx, week - 1] * (W.ACTION_DELAY_MAX_DAYS + 1)).astype(int)
        now = {}
        for j, (a, m) in enumerate((("RESHOOT_PHOTOS", do_r), ("COMPLETE_SPECS", do_s), ("ADD_INSPECTION_REPORT", do_i))):
            later = m & (delay[:, j] > 0)
            pending[a][later] = k + delay[later, j]
            now[a] = m & ~later
        reshot |= do_r                                            # decided: never re-decided
        do_r, do_s, do_i = now["RESHOOT_PHOTOS"], now["COMPLETE_SPECS"], now["ADD_INSPECTION_REPORT"]
        apply_action(s, "RESHOOT_PHOTOS", do_r, skill=dl["merch_skill"].to_numpy(),
                     noise=world.draws["reshoot_quality_noise"][idx])
        apply_action(s, "COMPLETE_SPECS", do_s)
        apply_action(s, "ADD_INSPECTION_REPORT", do_i)
        size = dl["drop_size_mean"].to_numpy() * (0.6 + 0.8 * world.draws["drop_size_u"][idx, week - 1])
        s["price_ask"] = np.where(do_p, np.round(s["price_ask"] * (1 - size), 2), s["price_ask"])
        if record:
            for etype, mask in (("PHOTOS_UPDATED", do_r), ("SPECS_UPDATED", do_s),
                                ("INSPECTION_ADDED", do_i), ("PRICE_CHANGE", do_p)):
                for i in np.flatnonzero(mask & (cal <= obs_end)):
                    events.append((v.at[i, "vehicle_id"], int(cal[i]), k, etype,
                                   *[s[c][i] for c in STATE_COLUMNS]))
    still = exit_day < 0
    exit_day[still] = last_day
    exit_type[still] = "ON_LOT"
    return {"exit_day": exit_day, "exit_type": exit_type, "events": events, "engagement": engagement,
            "final_state": s, "cumhaz": cumhaz}


def apply_action(s: dict, action: str, mask: np.ndarray, *, skill=None, noise=None) -> None:
    """Deterministic effect of a dealer task on listing state (shared with the oracle)."""
    if not np.any(mask):
        return
    if action == "RESHOOT_PHOTOS":
        target_q = np.clip(0.72 + 0.18 * skill + noise, 0.0, 0.97)
        s["photo_count"] = np.where(mask, np.maximum(s["photo_count"], 24 + np.round(4 * skill)).astype(int), s["photo_count"])
        s["angle_coverage"] = np.where(mask, 8, s["angle_coverage"])
        s["photo_quality_score"] = np.where(mask, np.maximum(s["photo_quality_score"], target_q), s["photo_quality_score"])
        s["background_clutter"] = np.where(mask, np.minimum(s["background_clutter"], 0.2), s["background_clutter"])
    elif action == "COMPLETE_SPECS":
        s["missing_specs_count"] = np.where(mask, 0, s["missing_specs_count"])
        s["spec_completeness_pct"] = np.where(mask, np.maximum(s["spec_completeness_pct"], 98.0), s["spec_completeness_pct"])
    elif action == "ADD_INSPECTION_REPORT":
        s["has_inspection_report"] = np.where(mask, True, s["has_inspection_report"])
    else:
        raise ValueError(f"unknown action {action}")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _poisson_ppf(u: np.ndarray, mu: np.ndarray) -> np.ndarray:
    from scipy.stats import poisson

    return poisson.ppf(np.clip(u, 1e-12, 1 - 1e-12), mu).astype(int)


def run(cfg=None, *, seed: int | None = None, arrivals_scale: float = 1.0,
        raw_dir: Path = RAW_DIR, truth_dir: Path = TRUTH_DIR, write: bool = True) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    world = build_world(cfg, seed=seed, arrivals_scale=arrivals_scale)
    out = simulate(world)
    to_date = lambda d: world.start + pd.to_timedelta(np.asarray(d), unit="D")  # noqa: E731
    v = world.vehicles
    snap_idx = (world.snapshot - world.start).days
    ev = pd.DataFrame(out["events"], columns=["vehicle_id", "day_idx", "day_on_lot", "event_type", *STATE_COLUMNS])
    ev["event_date"] = to_date(ev["day_idx"])
    ev["event_type"] = pd.Categorical(ev["event_type"], categories=EVENT_TYPES)
    ev = ev.sort_values(["vehicle_id", "day_idx", "event_type"], kind="stable").drop(columns="day_idx").reset_index(drop=True)
    ev["has_inspection_report"] = ev["has_inspection_report"].astype(bool)
    eng = pd.DataFrame(out["engagement"], columns=["vehicle_id", "week_on_lot", "day_idx", "leads"])
    eng["week_end_date"] = to_date(eng["day_idx"])
    eng = eng.drop(columns="day_idx")
    days = np.arange(snap_idx + 1)
    supply = pd.DataFrame([(to_date(d), r, sg, float(world.supply[d, ri, si]))
                           for d in days for ri, r in enumerate(W.REGIONS) for si, sg in enumerate(W.SEGMENTS)],
                          columns=["date", "region", "segment", "market_days_supply"])
    observed_cols = ["vehicle_id", "dealer_id", "region", "make", "model", "trim", "segment", "age_months",
                     "mileage", "has_warranty_info", "brightness"]
    vehicles = v[observed_cols].copy()
    vehicles["list_date"] = to_date(v["list_day"])
    dealers = world.dealers[["dealer_id", "region", "size_tier", "aged_limit_days"]].copy()
    truth_v = v[["vehicle_id", "fair_price_true", "frailty", "exit_budget", "list_day"]].copy()
    truth_v["latent_exit_day"] = out["exit_day"]
    truth_v["latent_exit_type"] = out["exit_type"]
    tables = {"dealers": dealers, "vehicles": vehicles, "listing_events": ev,
              "engagement_weekly": eng, "market_supply": supply}
    truth = {"truth_dealers": world.dealers, "truth_vehicles": truth_v}
    if write:
        raw_dir.mkdir(parents=True, exist_ok=True)
        truth_dir.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(raw_dir / f"{name}.parquet", index=False)
        for name, df in truth.items():
            df.to_parquet(truth_dir / f"{name}.parquet", index=False)
        np.savez_compressed(truth_dir / "draws.npz", supply=world.supply, **world.draws)
        meta = {"seed": int(cfg.get("simulation", "seed") if seed is None else seed),
                "start_date": str(world.start.date()), "snapshot_date": str(world.snapshot.date()),
                "n_vehicles": int(len(v)), "n_dealers": int(len(dealers)), "arrivals_scale": arrivals_scale,
                "weibull_shape": W.WEIBULL_SHAPE, "weibull_scale_days": W.WEIBULL_SCALE_DAYS}
        (truth_dir / "truth.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {**tables, **truth, "world": world, "sim": out}


def summarize(tables: dict) -> dict:
    ev = tables["listing_events"]
    exits = ev[ev["event_type"].isin(["SOLD_RETAIL", "WHOLESALED"])]
    retail = exits[exits["event_type"] == "SOLD_RETAIL"]
    tv = tables["truth_vehicles"]
    return {
        "vehicles": int(len(tables["vehicles"])),
        "observed_retail_sales": int(len(retail)),
        "observed_wholesale": int((exits["event_type"] == "WHOLESALED").sum()),
        "on_lot_at_snapshot": int(len(tables["vehicles"]) - len(exits)),
        "median_days_retail_sold": float(retail["day_on_lot"].median()),
        "latent_retail_share": float((tv["latent_exit_type"] == "SOLD_RETAIL").mean()),
        "events_by_type": ev["event_type"].value_counts().to_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--arrivals-scale", type=float, default=1.0)
    a = ap.parse_args()
    tables = run(seed=a.seed, arrivals_scale=a.arrivals_scale)
    print(json.dumps(summarize(tables), indent=2, default=str))


if __name__ == "__main__":
    main()
