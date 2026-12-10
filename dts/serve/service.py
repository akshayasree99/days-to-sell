"""Scoring service core: request records in, decisions out. No I/O here.

A request record is one vehicle on the lot today, in the units of the data
contract (``REQUEST_FIELDS``). The service:

1. validates each record; bad records are rejected individually with reasons
   that never contain the submitted values;
2. derives model features with the bundle's frozen encoders (fair value,
   dealer rate, calendar);
3. forecasts the conditional survival curve with the landmark risk model and
   turns it into stall signals;
4. plans tasks with the causal effect models and the randomized holdout, and
   (optionally) explains every unit that is flagged, in the WATCH tier or has
   a decision other than MONITOR against quick-selling peers;
   records may carry ``photos`` (base64), which are audited with the bundle's
   pinned photo scorer to fill the photo fields (``dts.serve.photo_intake``);
5. checks the batch for drift against the bundle's reference sample.

Inputs outside the training ranges, unknown categories or an unknown dealer
are still scored but routed to ``REVIEW_INPUT`` instead of an automatic task.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dts.detect.stall import risk_signals
from dts.explain.contrast import explain_units, narrative, select_peers
from dts.features import _calendar
from dts.fix.policy import apply_capacity, decision_id, plan
from dts.serve.photo_intake import apply_to_records

LOG = logging.getLogger("dts.service")
SCHEMA_VERSION = "2"

REQUEST_FIELDS: dict[str, tuple[str, bool]] = {   # name -> (kind, required)
    "vehicle_id": ("id", True), "dealer_id": ("id", True), "region": ("cat", True), "make": ("cat", True),
    "model": ("cat", True), "trim": ("cat", True), "segment": ("cat", True),
    "age_months": ("num", True), "mileage": ("num", True), "list_date": ("date", True),
    "price_ask": ("num", True), "initial_price_ask": ("num", True), "n_price_drops": ("num", True),
    "last_price_change_date": ("date", False), "photo_count": ("num", True), "angle_coverage": ("num", True),
    "photo_quality_score": ("num", True), "background_clutter": ("num", True), "brightness": ("num", True),
    "missing_specs_count": ("num", True), "spec_completeness_pct": ("num", True),
    "has_inspection_report": ("bool", True), "has_warranty_info": ("bool", True), "photos_reshot": ("bool", False),
    "market_days_supply": ("num", True), "leads_last_week": ("num", False), "leads_mean_to_date": ("num", False),
    "aged_limit_days": ("num", False),
}
HARD_RANGES = {"age_months": (0, 600), "mileage": (0, 1_000_000), "price_ask": (500, 500_000),
               "initial_price_ask": (500, 500_000), "n_price_drops": (0, 100), "photo_count": (0, 200),
               "angle_coverage": (0, 8), "photo_quality_score": (0, 1), "background_clutter": (0, 1),
               "brightness": (0, 1), "missing_specs_count": (0, 50), "spec_completeness_pct": (0, 100),
               "market_days_supply": (1, 1000), "leads_last_week": (0, 100_000), "leads_mean_to_date": (0, 100_000),
               "aged_limit_days": (14, 365)}
ID_MAX = 64


class InputError(ValueError):
    pass


def _check_id(v) -> bool:
    return isinstance(v, str) and 0 < len(v) <= ID_MAX and v.strip() == v and v.isprintable()


def validate_records(records: list[dict], as_of: pd.Timestamp,
                     extra_errors: dict[int, str] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Return (clean frame, rejections). Rejection reasons name fields, never values."""
    good, rejected, seen = [], [], set()
    extra_errors = extra_errors or {}
    for i, r in enumerate(records):
        errs = [f"photos: {extra_errors[i]}"] if i in extra_errors else []
        if not isinstance(r, dict):
            rejected.append({"index": i, "errors": ["record is not an object"]})
            continue
        unknown = set(r) - set(REQUEST_FIELDS)
        if unknown:
            errs.append(f"unknown field(s): {sorted(unknown)[:5]}")
        row = {}
        for f, (kind, req) in REQUEST_FIELDS.items():
            v = r.get(f)
            if v is None:
                if req:
                    errs.append(f"{f}: required")
                row[f] = None
                continue
            try:
                if kind == "id":
                    if not _check_id(v):
                        raise ValueError
                    row[f] = v
                elif kind == "cat":
                    if not isinstance(v, str) or not v or len(v) > ID_MAX:
                        raise ValueError
                    row[f] = v
                elif kind == "num":
                    if isinstance(v, bool):
                        raise ValueError
                    x = float(v)
                    if not np.isfinite(x):
                        raise ValueError
                    lo, hi = HARD_RANGES.get(f, (-np.inf, np.inf))
                    if not lo <= x <= hi:
                        errs.append(f"{f}: out of range [{lo}, {hi}]")
                    row[f] = x
                elif kind == "bool":
                    if not isinstance(v, bool):
                        raise ValueError
                    row[f] = v
                elif kind == "date":
                    d = pd.Timestamp(v)
                    if d.tz is not None:
                        d = d.tz_convert(None)
                    row[f] = d.normalize()
            except (ValueError, TypeError, OverflowError):
                errs.append(f"{f}: invalid {kind}")
        if not errs:
            if row["list_date"] >= as_of:
                errs.append("list_date: must be before as_of")
            elif row["last_price_change_date"] is not None and not (row["list_date"] <= row["last_price_change_date"] <= as_of):
                errs.append("last_price_change_date: must be between list_date and as_of")
            if row["vehicle_id"] in seen:
                errs.append("vehicle_id: duplicate in request")
        if errs:
            rejected.append({"index": i, "errors": errs})
        else:
            seen.add(row["vehicle_id"])
            good.append(row)
    return pd.DataFrame(good, columns=list(REQUEST_FIELDS)), rejected


def build_state(df: pd.DataFrame, bundle: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    ctx = bundle["context"]
    cfg = bundle["config"]
    st = df.copy()
    st["at"] = as_of
    st["age_days"] = (as_of - st["list_date"]).dt.days.astype(int)
    for c in ("has_inspection_report", "has_warranty_info"):
        st[c] = st[c].astype(float)
    st["photos_reshot"] = st["photos_reshot"].fillna(False).astype(bool)
    st["aged_limit_days"] = st["aged_limit_days"].fillna(float(cfg.get("stall", "default_aged_limit_days")))
    for c in ("leads_last_week", "leads_mean_to_date"):
        st[c] = st[c].astype(float)
    fair = ctx.fair_value.predict(st)
    st["fair_value_hat"] = fair
    st["price_position"] = st["price_ask"] / fair - 1.0
    st["price_change_pct"] = st["price_ask"] / st["initial_price_ask"] - 1.0
    since = (as_of - pd.to_datetime(st["last_price_change_date"])).dt.days
    st["days_since_price_change"] = since.fillna(st["age_days"]).astype(float)
    st["month_sin"], st["month_cos"] = _calendar(st["at"])
    st["dealer_rate_log_ratio"] = ctx.dealer.transform(st["dealer_id"])
    st["dealer_known"] = ctx.dealer.known(st["dealer_id"])
    return st


def input_review_flags(st: pd.DataFrame, bundle: dict) -> pd.Series:
    """Reasons a unit should not get an automatic task: unseen category/dealer or outside training range."""
    ctx = bundle["context"]
    ranges = bundle["training_ranges"]
    reasons = pd.Series([""] * len(st), index=st.index, dtype=object)

    def add(mask, text):
        reasons.loc[mask] = reasons.loc[mask].where(reasons.loc[mask] == "", reasons.loc[mask] + ";") + text

    for c, cats in ctx.categories.items():
        add(~st[c].astype(str).isin(cats), f"UNSEEN_{c.upper()}")
    add(~st["dealer_known"], "UNSEEN_DEALER")
    for c, (lo, hi) in ranges.items():
        add((st[c] < lo) | (st[c] > hi), f"OUT_OF_TRAINING_RANGE_{c.upper()}")
    # A car younger than one week has no completed week of leads yet: that is expected, and
    # the model handles it. Missing leads after the first week is a data-feed problem.
    add(st["leads_last_week"].isna() & (st["age_days"] >= 7), "MISSING_LEADS")
    return reasons


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 50 or len(cur) < 50:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(((c - r) * np.log(c / r)).sum())


DRIFT_FEATURES = ("price_position", "photo_quality_score", "missing_specs_count", "market_days_supply",
                  "leads_last_week", "age_days", "mileage", "p_no_sale_30d")


@dataclass
class Scorer:
    bundle: dict

    @property
    def version(self) -> str:
        return self.bundle["version"]

    def score(self, records: list[dict], *, as_of: str, cycle_id: str | None = None, explain: bool = False) -> dict:
        t0 = time.time()
        cfg = self.bundle["config"]
        as_of_ts = pd.Timestamp(as_of).normalize()
        if as_of_ts < pd.Timestamp(self.bundle["as_of"]) - pd.Timedelta(days=1):
            raise InputError("as_of is earlier than the bundle's training cutoff")
        if len(records) > int(cfg.get("serving", "max_batch_rows")):
            raise InputError("too many records in one request")
        cycle = cycle_id or f"{as_of_ts.isocalendar().year}-W{as_of_ts.isocalendar().week:02d}"
        records, audits, photo_errors = apply_to_records(records, self.bundle.get("photo_scorer"))
        df, rejected = validate_records(records, as_of_ts, photo_errors)
        if df.empty:
            return {"bundle_version": self.version, "as_of": str(as_of_ts.date()), "cycle_id": cycle,
                    "decisions": [], "rejected": rejected, "drift": {}, "seconds": round(time.time() - t0, 3)}
        chunk = int(cfg.get("serving", "score_chunk_rows"))
        parts = [self._score_chunk(df.iloc[i:i + chunk].reset_index(drop=True), as_of_ts, cycle, explain)
                 for i in range(0, len(df), chunk)]
        out = pd.concat(parts, ignore_index=True)
        cap = cfg.raw.get("fix", {}).get("max_queue_share_per_dealer")
        cap = None if cap is None or (isinstance(cap, dict) and cap.get("value") is None) \
            else float(cfg.get("fix", "max_queue_share_per_dealer"))
        out = apply_capacity(out, out["dealer_id"].to_numpy(), cap)
        audit_by_vid = {records[i]["vehicle_id"]: a for i, a in audits.items()}
        out["photo_source"] = np.where(out["vehicle_id"].isin(list(audit_by_vid)), "audit", "request")
        out["photo_duplicate_share"] = out["vehicle_id"].map(
            {k: a["photo_duplicate_share"] for k, a in audit_by_vid.items()})
        drift = self._drift(out)
        return {"bundle_version": self.version, "as_of": str(as_of_ts.date()), "cycle_id": cycle,
                "decisions": out.drop(columns=[c for c in out.columns if c.startswith("_")]).to_dict("records"),
                "rejected": rejected, "drift": drift, "seconds": round(time.time() - t0, 3)}

    def _score_chunk(self, df: pd.DataFrame, as_of: pd.Timestamp, cycle: str, explain: bool) -> pd.DataFrame:
        b, cfg = self.bundle, self.bundle["config"]
        st = build_state(df, b, as_of)
        max_age = int(st["age_days"].max())
        outl = b["structural_model"].survival(st.assign(age_days=0), max_age + 1, from_age=False)
        outlasted = outl[np.arange(len(st)), st["age_days"].to_numpy(int)]
        recal = b.get("recalibrator") if b.get("recalibration_enabled") else None
        _, sig = risk_signals(b["risk_model"], st, cfg, recalibrator=recal, outlasted=outlasted)
        effects = {k: m for k, m in b["effect_models"].items() if b["effect_gates"].get(k, {}).get("enabled")}
        decisions = plan(st, sig, _EnabledEffects(effects), b["structural_model"], cfg, cycle_id=cycle,
                         reshot=st["photos_reshot"].to_numpy())
        review = input_review_flags(st, b)
        auto = decisions["decision"].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"]) & (review != "")
        decisions.loc[auto, "decision"] = "REVIEW_INPUT"
        decisions.loc[auto, "reason"] = review[auto]
        decisions.loc[auto, "tasks"] = ""
        out = pd.concat([st[["vehicle_id", "dealer_id"]].reset_index(drop=True),
                         sig.round(4).reset_index(drop=True),
                         decisions.drop(columns=["vehicle_id"]).reset_index(drop=True)], axis=1)
        out["price_position"] = st["price_position"].round(4).to_numpy()
        out["input_review_flags"] = review.to_numpy()
        out["decision_id"] = [decision_id(self.version, v, str(as_of.date())) for v in out["vehicle_id"]]
        if "PRICE_DROP" in b["effect_models"]:
            pdm = b["effect_models"]["PRICE_DROP"].score(st)
            out["info_price_drop_effect_point"] = pdm["effect_point"].round(4).to_numpy()
            out["info_price_drop_effect_lcb"] = pdm["effect_lcb"].round(4).to_numpy()
        out["explanation"] = None
        out["explanation_status"] = "NOT_REQUESTED" if not explain else "NOT_AT_RISK"
        if explain:
            # Every unit someone may act on gets an explanation: flagged stalls, the WATCH tier
            # and any unit whose decision is not MONITOR (tasks, holdout, reviews).
            need = (sig["stall_flag"].to_numpy() | sig["fix_eligible"].to_numpy()
                    | (decisions["decision"].to_numpy() != "MONITOR"))
            risk = np.flatnonzero(need)
            if len(risk):
                units = st.iloc[risk].reset_index(drop=True)
                pool = b["peer_pool"]
                peers = select_peers(units, pool, int(cfg.get("explain", "n_peers")), int(cfg.get("explain", "min_peers")))
                exp = explain_units(units, pool, peers, b["structural_model"],
                                    horizon=int(cfg.get("detect", "rmst_horizon_days")))
                for k, e in zip(risk, exp):
                    e["narrative"] = narrative(e)
                    out.at[k, "explanation"] = e
                    out.at[k, "explanation_status"] = "EXPLAINED" if e.get("n_peers") else "NO_COMPARABLE_PEERS"
        for c in DRIFT_FEATURES:
            out[f"_{c}"] = st[c].to_numpy() if c in st else out.get(c)
        return out

    def _drift(self, out: pd.DataFrame) -> dict:
        ref = self.bundle.get("drift_reference")
        alert = float(self.bundle["config"].get("serving", "drift_psi_alert"))
        if ref is None or len(out) < 200:
            return {"checked": False, "reason": "batch smaller than 200 units"}
        vals = {c: round(psi(ref[c].to_numpy(), out[f"_{c}"].to_numpy()), 4) for c in DRIFT_FEATURES if c in ref}
        flagged = sorted(c for c, v in vals.items() if np.isfinite(v) and v >= alert)
        if flagged:
            LOG.warning("drift_alert features=%s", ",".join(flagged))
        return {"checked": True, "psi": vals, "alert_threshold": alert, "alerts": flagged}


class _EnabledEffects(dict):
    """Effect models for enabled tasks; a disabled task's lookups return a never-qualifying stub."""

    def __missing__(self, key):
        return _NeverQualifies()


class _NeverQualifies:
    def score(self, state: pd.DataFrame) -> pd.DataFrame:
        n = len(state)
        return pd.DataFrame({"effect_point": np.full(n, np.nan), "effect_group": np.zeros(n, int),
                             "effect_group_mean": np.full(n, np.nan), "effect_lcb": np.full(n, np.nan)})


def records_from_inventory(inv: pd.DataFrame, reshot: set[str] | None = None) -> list[dict]:
    """Adapter: an as-of inventory frame (``dts.features.inventory_state``) -> request records."""
    out = []
    reshot = reshot or set()
    for r in inv.itertuples(index=False):
        d = r._asdict()
        rec = {}
        for f, (kind, _) in REQUEST_FIELDS.items():
            v = d.get(f)
            if f == "photos_reshot":
                v = d["vehicle_id"] in reshot
            if v is None or (isinstance(v, float) and np.isnan(v)) or (v is pd.NaT):
                rec[f] = None
                continue
            if kind == "date":
                rec[f] = str(pd.Timestamp(v).date())
            elif kind == "bool":
                rec[f] = bool(v)
            elif kind == "num":
                rec[f] = float(v)
            else:
                rec[f] = str(v)
        out.append(rec)
    return out
