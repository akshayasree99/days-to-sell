"""As-of feature construction from event logs.

Everything here is computed from what was visible *at* a cutoff date ``as_of``:
events dated before the cutoff, fair-value and dealer encodings fitted on data
before the cutoff. This is the guard against the leakage a single inventory
snapshot invites: in a snapshot, a slow car's *final* price (after drops)
looks like the cause of its slow sale.

Two frames are produced:

* ``person_period``: training rows, one per vehicle per 7-day interval on lot,
  with the listing state at the start of the interval, the exposure (days) in
  the interval and whether a retail sale happened in it. A wholesale exit
  ends retail follow-up (cause-specific censoring). This is the
  piecewise-exponential data layout (Bender et al., 2021) that lets any
  Poisson learner model time-varying covariates.
* ``inventory_state``: one row per vehicle on the lot at ``as_of`` with its
  current listing state, age and summaries; this is what the service scores.

A change dated day *d* becomes effective on day *d+1*; ``LISTED`` is effective
on the list date.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LISTING_STATE = ("price_ask", "photo_count", "angle_coverage", "photo_quality_score", "background_clutter",
                 "missing_specs_count", "spec_completeness_pct", "has_inspection_report")
CATEGORICAL = ("make", "model", "trim", "segment", "region")
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "photo": ("photo_count", "angle_coverage", "photo_quality_score", "background_clutter", "brightness"),
    "listing": ("missing_specs_count", "spec_completeness_pct", "has_inspection_report", "has_warranty_info"),
    "price": ("price_position", "price_change_pct", "n_price_drops", "days_since_price_change"),
    "market": ("market_days_supply", "month_sin", "month_cos", "dealer_rate_log_ratio"),
    "vehicle": ("make", "model", "trim", "segment", "region", "age_months", "mileage"),
}
FEATURES: tuple[str, ...] = tuple(f for g in FEATURE_GROUPS.values() for f in g)
TIME_FEATURE = "week_on_lot"
MODEL_FEATURES: tuple[str, ...] = (TIME_FEATURE, *FEATURES)
# Engagement is a leading indicator (shoppers react before they buy), so the
# Detect *risk* model uses it. It is also a mediator of listing quality and
# price, so the *structural* model used by Explain and Fix excludes it.
ENGAGEMENT: tuple[str, ...] = ("leads_last_week", "leads_mean_to_date")
RISK_FEATURES: tuple[str, ...] = (*MODEL_FEATURES, *ENGAGEMENT)
EXIT_TYPES = ("SOLD_RETAIL", "WHOLESALED")
FAIR_VALUE_FEATURES = ("make", "model", "trim", "segment", "region", "age_months", "mileage")


# --------------------------------------------------------------------------- fair value
@dataclass
class FairValueModel:
    """Vehicle-only market value (log list price), fitted on listings before the cutoff."""

    model: object = None
    categories: dict[str, list[str]] = field(default_factory=dict)

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[list(FAIR_VALUE_FEATURES)].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c].astype(str), categories=self.categories[c])
        return x

    def fit(self, df: pd.DataFrame, log_price: np.ndarray, seed: int = 0) -> "FairValueModel":
        import lightgbm as lgb

        self.categories = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}
        self.model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                       min_child_samples=80, subsample=0.8, subsample_freq=1,
                                       random_state=seed, verbose=-1)
        self.model.fit(self._x(df), log_price)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(self._x(df)))


def fit_fair_value(listed: pd.DataFrame, seed: int = 0, folds: int = 5) -> tuple[FairValueModel, np.ndarray]:
    """Full model for scoring plus out-of-fold estimates for the training rows."""
    y = np.log(listed["initial_price_ask"].to_numpy(float))
    oof = np.empty(len(listed))
    fold = np.random.default_rng(seed).integers(0, folds, len(listed))
    for k in range(folds):
        m = fold == k
        oof[m] = FairValueModel().fit(listed[~m], y[~m], seed).predict(listed[m])
    return FairValueModel().fit(listed, y, seed), oof


# --------------------------------------------------------------------------- dealer encoding
@dataclass
class DealerEncoder:
    """Shrunken log ratio of a dealer's retail sale rate to the network rate.

    Fitted on exposure before the cutoff; unseen dealers get 0 (network rate).
    Training rows use 5-fold out-of-fold values (folds by vehicle), so a car's
    own outcome never enters its own feature. Leave-one-out encoding is *not*
    used: gradient-boosted trees can read a car's own label back out of the
    tiny LOO shift (we measured it: calibration error 0.19 with LOO).
    """

    prior_exposure_days: float = 3000.0
    global_rate: float = 0.0
    sales: dict[str, float] = field(default_factory=dict)
    exposure: dict[str, float] = field(default_factory=dict)

    def fit(self, dealer: pd.Series, sold: np.ndarray, exposure: np.ndarray) -> "DealerEncoder":
        g = pd.DataFrame({"d": dealer.astype(str).to_numpy(), "s": sold, "e": exposure}).groupby("d").sum()
        self.global_rate = float(g["s"].sum() / max(g["e"].sum(), 1.0))
        self.sales, self.exposure = g["s"].to_dict(), g["e"].to_dict()
        return self

    def _value(self, s, e):
        a = self.prior_exposure_days
        return np.log((s + a * self.global_rate) / (e + a)) - np.log(self.global_rate)

    def transform(self, dealer: pd.Series) -> np.ndarray:
        d = dealer.astype(str)
        s = d.map(self.sales).fillna(0.0).to_numpy(float)
        e = d.map(self.exposure).fillna(0.0).to_numpy(float)
        return self._value(s, e)

    @staticmethod
    def out_of_fold(dealer: pd.Series, sold: np.ndarray, exposure: np.ndarray, seed: int = 0,
                    folds: int = 5) -> np.ndarray:
        fold = np.random.default_rng(seed + 7).integers(0, folds, len(dealer))
        out = np.empty(len(dealer))
        for k in range(folds):
            m = fold == k
            enc = DealerEncoder().fit(dealer[~m], sold[~m], exposure[~m])
            out[m] = enc.transform(dealer[m])
        return out

    def known(self, dealer: pd.Series) -> np.ndarray:
        return dealer.astype(str).isin(self.exposure.keys()).to_numpy()


# --------------------------------------------------------------------------- helpers
def _effective(events: pd.DataFrame) -> pd.DataFrame:
    ev = events[~events["event_type"].isin(EXIT_TYPES)].copy()
    ev["effective_date"] = ev["event_date"] + pd.to_timedelta(np.where(ev["event_type"] == "LISTED", 0, 1), unit="D")
    ev["is_price_change"] = (ev["event_type"] == "PRICE_CHANGE").astype(int)
    ev = ev.sort_values(["vehicle_id", "effective_date"], kind="stable")
    ev["n_price_drops"] = ev.groupby("vehicle_id")["is_price_change"].cumsum()
    ev["last_price_change_date"] = ev["effective_date"].where(ev["is_price_change"] == 1)
    ev["last_price_change_date"] = ev.groupby("vehicle_id")["last_price_change_date"].ffill()
    return ev


def _exits(events: pd.DataFrame) -> pd.DataFrame:
    ex = events[events["event_type"].isin(EXIT_TYPES)][["vehicle_id", "event_type", "event_date", "day_on_lot"]]
    return ex.drop_duplicates("vehicle_id", keep="first").set_index("vehicle_id")


def _state_asof(ev_eff: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Listing state for each (vehicle_id, at) in ``keys`` from effective events."""
    left = keys.reset_index().rename(columns={"index": "_row"}).sort_values("at", kind="stable")
    right = ev_eff[["vehicle_id", "effective_date", *LISTING_STATE, "n_price_drops", "last_price_change_date"]] \
        .sort_values("effective_date", kind="stable")
    out = pd.merge_asof(left, right, left_on="at", right_on="effective_date", by="vehicle_id", direction="backward")
    return out.sort_values("_row").set_index("_row")


def _supply_asof(supply: pd.DataFrame, region: pd.Series, segment: pd.Series, at: pd.Series) -> np.ndarray:
    """Market days' supply on the most recent date strictly before ``at`` (yesterday's feed)."""
    s = supply.sort_values("date")
    left = pd.DataFrame({"region": region.to_numpy(), "segment": segment.to_numpy(),
                         "at": (pd.to_datetime(at) - pd.Timedelta(days=1)).to_numpy(), "_row": np.arange(len(at))})
    left = left.sort_values("at", kind="stable")
    out = pd.merge_asof(left, s, left_on="at", right_on="date", by=["region", "segment"], direction="backward")
    vals = out.sort_values("_row")["market_days_supply"].to_numpy(float)
    return np.where(np.isfinite(vals), vals, 45.0)


def _engagement_asof(eng: pd.DataFrame | None, vehicle_id: pd.Series, at: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Leads in the most recent completed week before ``at`` and the mean over completed weeks."""
    n = len(vehicle_id)
    if eng is None or eng.empty:
        return np.full(n, np.nan), np.full(n, np.nan)
    e = eng.sort_values(["vehicle_id", "week_end_date"]).copy()
    e["cum"] = e.groupby("vehicle_id")["leads"].cumsum()
    e["k"] = e.groupby("vehicle_id").cumcount() + 1
    left = pd.DataFrame({"vehicle_id": vehicle_id.to_numpy(), "at": pd.to_datetime(at).to_numpy(),
                         "_row": np.arange(n)}).sort_values("at", kind="stable")
    right = e[["vehicle_id", "week_end_date", "leads", "cum", "k"]].sort_values("week_end_date", kind="stable")
    out = pd.merge_asof(left, right, left_on="at", right_on="week_end_date", by="vehicle_id",
                        direction="backward", allow_exact_matches=False).sort_values("_row")
    return out["leads"].to_numpy(float), (out["cum"] / out["k"]).to_numpy(float)


def _calendar(at: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    doy = pd.to_datetime(at).dt.day_of_year.to_numpy(float)
    ang = 2 * np.pi * doy / 365.25
    return np.sin(ang), np.cos(ang)


def _finish(frame: pd.DataFrame, fair_hat: np.ndarray, initial_price: np.ndarray) -> pd.DataFrame:
    frame["price_position"] = frame["price_ask"].to_numpy(float) / fair_hat - 1.0
    frame["price_change_pct"] = frame["price_ask"].to_numpy(float) / initial_price - 1.0
    last = pd.to_datetime(frame["last_price_change_date"])
    since = (pd.to_datetime(frame["at"]) - last).dt.days
    frame["days_since_price_change"] = since.fillna(frame["age_days"]).to_numpy(float)
    frame["month_sin"], frame["month_cos"] = _calendar(frame["at"])
    frame["has_inspection_report"] = frame["has_inspection_report"].astype(float)
    frame["has_warranty_info"] = frame["has_warranty_info"].astype(float)
    return frame


@dataclass
class AsOfContext:
    """Encoders fitted on data visible before ``as_of``. Saved inside model bundles."""

    as_of: pd.Timestamp
    fair_value: FairValueModel
    dealer: DealerEncoder
    interval_days: int
    categories: dict[str, list[str]]


def _listed_frame(tables: dict, as_of: pd.Timestamp, lookback_days: int | None) -> pd.DataFrame:
    v = tables["vehicles"]
    first = tables["listing_events"]
    first = first[first["event_type"] == "LISTED"][["vehicle_id", "price_ask"]] \
        .rename(columns={"price_ask": "initial_price_ask"})
    v = v.merge(first, on="vehicle_id", how="inner")
    m = v["list_date"] < as_of
    if lookback_days is not None:
        m &= v["list_date"] >= as_of - pd.Timedelta(days=lookback_days)
    return v[m].reset_index(drop=True)


def build_training(tables: dict, as_of: pd.Timestamp, *, interval_days: int = 7,
                   lookback_days: int | None = 540, seed: int = 0) -> tuple[pd.DataFrame, AsOfContext, pd.DataFrame]:
    """Person-period training rows observed strictly before ``as_of``.

    Returns (person_period, context, per-vehicle summary).
    """
    as_of = pd.Timestamp(as_of)
    events = tables["listing_events"]
    events = events[events["event_date"] < as_of]
    v = _listed_frame(tables, as_of, lookback_days)
    exits = _exits(events)
    ex = exits.reindex(v["vehicle_id"])
    observed_days = (as_of - v["list_date"]).dt.days.to_numpy()       # days fully before as_of
    exit_days = ex["day_on_lot"].to_numpy(float)
    has_exit = np.isfinite(exit_days)
    end_days = np.where(has_exit, exit_days, observed_days).astype(int)
    retail = has_exit & (ex["event_type"].to_numpy() == "SOLD_RETAIL")

    fair_model, fair_oof = fit_fair_value(v, seed=seed)
    dealer = DealerEncoder().fit(v["dealer_id"], retail.astype(float), end_days.astype(float))

    n_int = np.ceil(np.maximum(end_days, 1) / interval_days).astype(int)
    rep = np.repeat(np.arange(len(v)), n_int)
    j = np.concatenate([np.arange(k) for k in n_int])
    start_day = j * interval_days
    exposure = np.minimum(interval_days, end_days[rep] - start_day).astype(float)
    last = j == n_int[rep] - 1
    event = (last & retail[rep]).astype(int)
    event_w = (last & (has_exit & ~retail)[rep]).astype(int)
    keep = exposure > 0
    rep, j, exposure, event, event_w = rep[keep], j[keep], exposure[keep], event[keep], event_w[keep]

    pp = v.iloc[rep][["vehicle_id", "dealer_id", "region", "make", "model", "trim", "segment", "age_months",
                      "mileage", "has_warranty_info", "brightness", "list_date"]].reset_index(drop=True)
    pp["at"] = pp["list_date"] + pd.to_timedelta(j * interval_days, unit="D")
    pp["age_days"] = j * interval_days
    pp[TIME_FEATURE] = j
    pp["exposure"] = exposure
    pp["event"] = event
    pp["event_wholesale"] = event_w
    limits = tables["dealers"].set_index("dealer_id")["aged_limit_days"]
    pp["aged_limit_days"] = pp["dealer_id"].map(limits).to_numpy(float)
    pp[AGED_FEATURE] = pp["aged_limit_days"].to_numpy(float) - pp["age_days"].to_numpy(float)
    st = _state_asof(_effective(events), pp[["vehicle_id", "at"]])
    for c in (*LISTING_STATE, "n_price_drops", "last_price_change_date"):
        pp[c] = st[c].to_numpy()
    pp["market_days_supply"] = _supply_asof(tables["market_supply"], pp["region"], pp["segment"], pp["at"])
    eng = tables.get("engagement_weekly")
    if eng is not None:
        eng = eng[eng["week_end_date"] < as_of]
    pp["leads_last_week"], pp["leads_mean_to_date"] = _engagement_asof(eng, pp["vehicle_id"], pp["at"])
    dealer_oof = DealerEncoder.out_of_fold(v["dealer_id"], retail.astype(float), end_days.astype(float), seed)
    pp["dealer_rate_log_ratio"] = dealer_oof[rep]
    pp = _finish(pp, fair_oof[rep], v["initial_price_ask"].to_numpy(float)[rep])
    categories = {c: sorted(v[c].astype(str).unique()) for c in CATEGORICAL}
    ctx = AsOfContext(as_of, fair_model, dealer, interval_days, categories)
    summary = pd.DataFrame({"vehicle_id": v["vehicle_id"], "duration_days": end_days, "retail_sold": retail,
                            "wholesaled": has_exit & ~retail, "list_date": v["list_date"]})
    return pp, ctx, summary


def inventory_state(tables: dict, as_of: pd.Timestamp, ctx: AsOfContext) -> pd.DataFrame:
    """One row per vehicle on the lot at the start of ``as_of`` (listed before it, no exit before it)."""
    as_of = pd.Timestamp(as_of)
    events = tables["listing_events"]
    events = events[events["event_date"] < as_of]
    v = _listed_frame(tables, as_of, None)
    exited = set(_exits(events).index)
    v = v[~v["vehicle_id"].isin(exited)].reset_index(drop=True)
    st = _state_asof(_effective(events), pd.DataFrame({"vehicle_id": v["vehicle_id"], "at": as_of}))
    for c in (*LISTING_STATE, "n_price_drops", "last_price_change_date"):
        v[c] = st[c].to_numpy()
    v["at"] = as_of
    v["age_days"] = (as_of - v["list_date"]).dt.days
    v["market_days_supply"] = _supply_asof(tables["market_supply"], v["region"], v["segment"], v["at"])
    v["dealer_rate_log_ratio"] = ctx.dealer.transform(v["dealer_id"])
    v["dealer_known"] = ctx.dealer.known(v["dealer_id"])
    eng = tables.get("engagement_weekly")
    if eng is not None:
        eng = eng[eng["week_end_date"] < as_of]
    v["leads_last_week"], v["leads_mean_to_date"] = _engagement_asof(eng, v["vehicle_id"], v["at"])
    dealers = tables["dealers"].set_index("dealer_id")["aged_limit_days"]
    v["aged_limit_days"] = v["dealer_id"].map(dealers)
    v[AGED_FEATURE] = v["aged_limit_days"].to_numpy(float) - v["age_days"].to_numpy(float)
    fair = ctx.fair_value.predict(v)
    v["fair_value_hat"] = fair
    return _finish(v, fair, v["initial_price_ask"].to_numpy(float))


def residual_outcomes(tables: dict, inventory: pd.DataFrame, as_of: pd.Timestamp,
                      observe_until: pd.Timestamp) -> pd.DataFrame:
    """Observed residual time (days after ``as_of``) for evaluation: retail sale is the event;
    wholesale and the end of observation censor it."""
    ev = tables["listing_events"]
    ev = ev[ev["event_date"] <= observe_until]
    ex = _exits(ev).reindex(inventory["vehicle_id"])
    age = inventory["age_days"].to_numpy(int)
    total_obs = (pd.Timestamp(observe_until) - inventory["list_date"]).dt.days.to_numpy() + 1
    exit_days = ex["day_on_lot"].to_numpy(float)
    has = np.isfinite(exit_days)
    resid = np.where(has, exit_days, total_obs) - age
    return pd.DataFrame({"vehicle_id": inventory["vehicle_id"].to_numpy(),
                         "residual_days": np.maximum(resid, 0.5),
                         "retail_event": has & (ex["event_type"].to_numpy() == "SOLD_RETAIL"),
                         "wholesaled": has & (ex["event_type"].to_numpy() == "WHOLESALED")})


LANDMARK_FEATURE = "weeks_since_landmark"
LANDMARK_FEATURES: tuple[str, ...] = (*RISK_FEATURES, LANDMARK_FEATURE)
# Days until the dealer's aged-unit (wholesale) limit at the start of each interval.
# It drives the wholesale hazard of the competing-risk model and is known in
# advance (dealer policy), so it moves with time like the calendar does.
AGED_FEATURE = "days_to_aged_limit"
COMPETING_FEATURES: tuple[str, ...] = (*LANDMARK_FEATURES, AGED_FEATURE)


def landmark_rows(pp: pd.DataFrame, *, horizon_days: int, interval_days: int = 7,
                  max_landmark_week: int = 16) -> pd.DataFrame:
    """Landmark (dynamic prediction) rows from person-period rows.

    For every vehicle and every landmark week ``w`` it was on the lot, emit the
    following intervals ``j = w .. w + L - 1`` with covariates frozen at the
    landmark and the calendar moving with ``j``. A hazard learned on these rows
    is the hazard *under the dealer's usual future behaviour* (price drops,
    re-shoots ...), which is what a forecast must predict; a model with
    time-varying covariates frozen at today's values would assume the dealer
    does nothing (van Houwelingen, Scand. J. Stat. 2007).
    """
    pp = pp.sort_values(["vehicle_id", TIME_FEATURE], kind="stable").reset_index(drop=True)
    L = int(np.ceil(horizon_days / interval_days)) + 1
    first = pp.groupby("vehicle_id", sort=False).cumcount().to_numpy()
    n_veh = pp.groupby("vehicle_id", sort=False)[TIME_FEATURE].transform("size").to_numpy()
    lm_idx, tgt_idx = [], []
    for off in range(L):
        ok = (first + off < n_veh) & (pp[TIME_FEATURE].to_numpy() <= max_landmark_week)
        lm = np.flatnonzero(ok)
        lm_idx.append(lm)
        tgt_idx.append(lm + off)
    lm_idx, tgt_idx = np.concatenate(lm_idx), np.concatenate(tgt_idx)
    cols = [c for c in (*FEATURES, *ENGAGEMENT, "vehicle_id") if c in pp.columns and c not in ("month_sin", "month_cos")]
    out = pp.iloc[lm_idx][cols].reset_index(drop=True)
    tgt = pp.iloc[tgt_idx].reset_index(drop=True)
    out[TIME_FEATURE] = tgt[TIME_FEATURE].to_numpy()
    out[LANDMARK_FEATURE] = tgt[TIME_FEATURE].to_numpy() - pp[TIME_FEATURE].to_numpy()[lm_idx]
    out["month_sin"], out["month_cos"] = tgt["month_sin"].to_numpy(), tgt["month_cos"].to_numpy()
    out["exposure"], out["event"] = tgt["exposure"].to_numpy(), tgt["event"].to_numpy()
    if "event_wholesale" in tgt:
        out["event_wholesale"] = tgt["event_wholesale"].to_numpy()
    if AGED_FEATURE in tgt:
        out[AGED_FEATURE] = tgt[AGED_FEATURE].to_numpy()
    return out


def future_grid(state: pd.DataFrame, *, interval_days: int, horizon_days: int, from_age: bool = True,
                overrides: dict | None = None, landmark: bool = False) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Expand current-state rows into future intervals with covariates frozen at today's values
    (calendar features move with the date). Returns (rows, unit index, exposure days).

    With ``from_age`` the grid starts at each unit's current age (conditional survival);
    otherwise at day 0 (the curve from listing under today's listing state).
    """
    st = state.reset_index(drop=True)
    if overrides:
        st = st.copy()
        for c, val in overrides.items():
            st[c] = val
    age = st["age_days"].to_numpy(int) if from_age else np.zeros(len(st), int)
    end = age + horizon_days
    j0 = age // interval_days
    j1 = np.ceil(end / interval_days).astype(int)
    counts = j1 - j0
    rep = np.repeat(np.arange(len(st)), counts)
    starts = np.repeat(j0, counts)
    j = starts + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    lo = np.maximum(j * interval_days, age[rep])
    hi = np.minimum((j + 1) * interval_days, end[rep])
    exposure = (hi - lo).astype(float)
    cols = [c for c in (*FEATURES, *ENGAGEMENT) if c in st.columns]
    rows = st.iloc[rep][cols].reset_index(drop=True)
    rows[TIME_FEATURE] = j
    at = st["at"].to_numpy()[rep] + pd.to_timedelta(lo - age[rep], unit="D")
    rows["month_sin"], rows["month_cos"] = _calendar(pd.Series(at))
    if "aged_limit_days" in st.columns:
        rows[AGED_FEATURE] = st["aged_limit_days"].to_numpy(float)[rep] - lo
    if landmark:
        rows[LANDMARK_FEATURE] = j - j0[rep]
    elif not from_age:
        rows["days_since_price_change"] = np.minimum(rows["days_since_price_change"].to_numpy(float), lo)
    else:
        rows["days_since_price_change"] = rows["days_since_price_change"].to_numpy(float) + (lo - age[rep])
    return rows, rep, exposure
