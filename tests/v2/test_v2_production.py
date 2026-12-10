"""v2.2 production fixes: trial design without immortal time, delayed tasks in the testbed, make-safe peers,
explanations for every actionable unit and their accuracy vs truth, photo intake, task export, adapters, console."""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dts.features import CATEGORICAL, build_training
from dts.fix.effects import TRIAL_FEATURES, build_trials, fit_effect_model

AS_OF = "2026-01-01"
NULL_WORLD = {"QUALITY_STRENGTH": 0.0, "ANGLE_EFFECT": 0.0, "PHOTO_COUNT_EFFECT": 0.0, "CLUTTER_EFFECT": 0.0,
              "MISSING_SPEC_EFFECT": 0.0, "INSPECTION_EFFECT_OLD": 0.0, "INSPECTION_EFFECT_NEW": 0.0}


@pytest.fixture(scope="module")
def ctx(world_tables):
    _, c, _ = build_training(world_tables, pd.Timestamp(AS_OF))
    return c


# ----------------------------------------------------------------------------- testbed: delayed tasks
def test_simulated_tasks_are_carried_out_after_the_weekly_review(world_tables):
    ev = world_tables["listing_events"]
    tasks = ev[ev["event_type"].isin(["PHOTOS_UPDATED", "SPECS_UPDATED", "INSPECTION_ADDED"])]
    off_review = (tasks["day_on_lot"] % 7 != 0).mean()
    assert 0.6 < off_review < 0.95                      # delays 0-6 days: most tasks land off the review day
    exits = ev[ev["event_type"].isin(["SOLD_RETAIL", "WHOLESALED"])].set_index("vehicle_id")["event_date"]
    after = tasks["event_date"].to_numpy() > exits.reindex(tasks["vehicle_id"]).to_numpy()
    assert not after.any()                              # a sold car never gets a task


# ----------------------------------------------------------------------------- trial design
def test_daily_trials_fix_treatment_at_time_zero(world_tables, ctx):
    from dts.fix.actions import EVENT_OF

    t = build_trials(world_tables, ctx, "RESHOOT_PHOTOS", design="daily", control_sample_rate=0.1)
    ev = world_tables["listing_events"]
    acts = set(zip(ev.loc[ev.event_type == EVENT_OF["RESHOOT_PHOTOS"], "vehicle_id"],
                   ev.loc[ev.event_type == EVENT_OF["RESHOOT_PHOTOS"], "event_date"]))
    tr = t[t.treated == 1]
    assert len(tr) > 50
    assert all((v, d) in acts for v, d in zip(tr.vehicle_id, tr.decision_date))   # treated = task that very day
    assert set(t.loc[t.treated == 1, "weight"]) == {1.0} and np.allclose(t.loc[t.treated == 0, "weight"], 10.0)
    again = build_trials(world_tables, ctx, "RESHOOT_PHOTOS", design="daily", control_sample_rate=0.1)
    pd.testing.assert_frame_equal(t, again)                                       # sample is deterministic


def test_weekly_window_design_lets_cars_sell_before_their_task(world_tables, ctx):
    """The v2.1 design's flaw, made visible: treated rows whose task came days after the decision day."""
    from dts.fix.actions import EVENT_OF

    t = build_trials(world_tables, ctx, "RESHOOT_PHOTOS", design="weekly_window")
    ev = world_tables["listing_events"]
    a = ev[ev.event_type == EVENT_OF["RESHOOT_PHOTOS"]][["vehicle_id", "event_date"]]
    m = t[t.treated == 1].merge(a, on="vehicle_id")
    m = m[(m.event_date >= m.decision_date) & (m.event_date < m.decision_date + pd.Timedelta(days=7))]
    assert (m.event_date > m.decision_date).mean() > 0.5


def test_weighted_aipw_recovers_effect_with_sampled_controls():
    rng = np.random.default_rng(3)
    n = 120_000
    df = pd.DataFrame({c: rng.normal(size=n) for c in TRIAL_FEATURES if c not in CATEGORICAL})
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b"], n)
    appeal = df["leads_last_week"].to_numpy()
    a = (rng.random(n) < 1 / (1 + np.exp(-(-3.2 - 1.0 * appeal)))).astype(int)      # rare, confounded
    y = (rng.random(n) < np.clip(1 / (1 + np.exp(-appeal)) + 0.08 * a, 0, 1)).astype(int)
    df["treated"], df["outcome"] = a, y
    df["vehicle_id"] = [f"V{i // 5}" for i in range(n)]
    df["dealer_id"], df["week"] = rng.choice(["D1", "D2"], n), rng.integers(1, 5, n)
    keep = (a == 1) | (rng.random(n) < 0.1)
    s = df[keep].reset_index(drop=True)
    s["weight"] = np.where(s["treated"] == 1, 1.0, 10.0)
    m = fit_effect_model(s, {c: ["a", "b"] for c in CATEGORICAL}, "T", placebo_reps=0)
    assert abs(m.ate["effect"] - 0.08) < 2.5 * m.ate["se"] + 0.01
    assert m.diagnostics["n_trials_population"] == pytest.approx(len(df), rel=0.03)


def test_daily_design_removes_bias_in_a_world_where_tasks_do_nothing(cfg):
    from dts.sim.scenarios import patched_world
    from dts.sim.simulator import run

    with patched_world(NULL_WORLD):
        out = run(cfg, seed=5, write=False)
    tables = {k: out[k] for k in ("dealers", "vehicles", "listing_events", "engagement_weekly", "market_supply")}
    for name in ("vehicles", "dealers"):
        for col in tables[name].columns:
            if tables[name][col].dtype == object:
                tables[name][col] = tables[name][col].astype(str)
    _, c, _ = build_training(tables, pd.Timestamp(AS_OF))
    est = {}
    for design in ("daily", "weekly_window"):
        m = fit_effect_model(build_trials(tables, c, "COMPLETE_SPECS", design=design), c.categories, "S", placebo_reps=0)
        est[design] = m.ate
    assert abs(est["daily"]["effect"]) < 2.5 * est["daily"]["se"]                 # no effect -> none found
    assert est["weekly_window"]["effect"] < est["daily"]["effect"] - 0.01           # old design: biased down


# ----------------------------------------------------------------------------- peers and explanations
def test_peers_keep_the_make_before_widening():
    from dts.explain.contrast import select_peers

    pool = pd.DataFrame({"make": ["Ford"] * 2 + ["Kia"] * 6 + ["Ford"] * 4,
                         "model": ["F150"] * 2 + ["X"] * 6 + ["Ranger"] * 4,
                         "trim": ["base"] * 12, "segment": ["truck"] * 12, "region": ["south"] * 12,
                         "age_months": np.arange(12) * 3 + 10, "mileage": np.arange(12) * 1000 + 5000})
    unit = pool.iloc[[0]].assign(age_months=11)
    p = select_peers(unit, pool, n_peers=8, min_peers=3)[0]
    assert p["tier"] == "T3_make_segment"
    assert set(pool.loc[p["peer_rows"], "make"]) == {"Ford"}


def test_every_actionable_unit_is_explained(loaded_bundle, world_records):
    from dts.serve.service import Scorer

    d = pd.DataFrame(Scorer(loaded_bundle).score(world_records[:400], as_of=AS_OF, explain=True)["decisions"])
    act = d["stall_flag"] | d["fix_eligible"] | (d["decision"] != "MONITOR")
    assert act.any()
    assert d.loc[act, "explanation_status"].isin(["EXPLAINED", "NO_COMPARABLE_PEERS"]).all()
    assert (d.loc[~act, "explanation_status"] == "NOT_AT_RISK").all()
    for e in d.loc[d.explanation_status == "EXPLAINED", "explanation"]:
        assert e["additivity_error"] < 1e-6 and not (e["tier"] == "T4_segment" and e["reliability"] == "HIGH")


def test_true_group_shapley_is_exact_and_additive(cfg):
    from dts.sim import world as W
    from dts.sim.explain_truth import _true_log_hazard, true_group_shapley
    from dts.sim.simulator import build_world

    w = build_world(cfg, seed=7)
    v = w.vehicles.iloc[:40].copy()
    v["market_days_supply"], v["month_sin"], v["month_cos"] = 45.0, 0.5, 0.8
    car, peer = v.iloc[:20].reset_index(drop=True), v.iloc[20:].reset_index(drop=True)
    phi = true_group_shapley(car, peer, w)
    fr = w.dealers.set_index("dealer_id")["demand_frailty"]
    gap = (-_true_log_hazard(car, car["fair_price_true"].to_numpy(), fr.loc[car.dealer_id].to_numpy())
           + _true_log_hazard(peer, peer["fair_price_true"].to_numpy(), fr.loc[peer.dealer_id].to_numpy()))
    assert np.allclose(phi.sum(1), gap, atol=1e-9)
    assert W.QUALITY_STRENGTH > 0


# ----------------------------------------------------------------------------- photos in serving
def _png(seed=0, size=256) -> str:
    from dts.explain.photos import synthetic_scene

    from PIL import Image
    import io

    img = Image.open(io.BytesIO(synthetic_scene(seed, size)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_photo_intake_fills_fields_and_refuses_bad_images(monkeypatch):
    from dts.serve import photo_intake as P

    a = P.audit_listing_b64([_png(1), _png(2), _png(1)])
    assert a["photo_count"] == 3 and 0 < a["photo_quality_score"] <= 1 and a["photo_duplicate_share"] > 0
    with pytest.raises(P.PhotoError, match="base64"):
        P.decode_photo("not base64!!")
    with pytest.raises(P.PhotoError, match="readable image"):
        P.decode_photo(base64.b64encode(b"plain text").decode())
    monkeypatch.setattr(P, "MAX_PIXELS", 1000)
    with pytest.raises(P.PhotoError, match="pixels"):
        P.decode_photo(_png(0))
    with pytest.raises(P.PhotoError, match="at most"):
        P.audit_listing_b64([_png(0)] * (P.MAX_PHOTOS + 1))


def test_score_records_can_carry_photos(loaded_bundle, world_records):
    from dts.serve.service import Scorer

    recs = [dict(world_records[0], photos=[_png(3), _png(4)]),
            dict(world_records[1], photos=["%%%"]), world_records[2]]
    res = Scorer(loaded_bundle).score(recs, as_of=AS_OF)
    d = {r["vehicle_id"]: r for r in res["decisions"]}
    assert d[world_records[0]["vehicle_id"]]["photo_source"] == "audit"
    assert d[world_records[2]["vehicle_id"]]["photo_source"] == "request"
    assert [r["index"] for r in res["rejected"]] == [1] and "photos:" in res["rejected"][0]["errors"][0]


def test_photo_audit_endpoint(bundle_root, monkeypatch, signing_key, tmp_path):
    from starlette.testclient import TestClient

    from dts.serve import bundle as B
    from dts.serve.api import create_app

    root, version = bundle_root
    monkeypatch.setattr(B, "BUNDLE_ROOT", root)
    monkeypatch.setenv("DTS_API_KEYS", "k" * 32)
    monkeypatch.setenv("DTS_ALLOW_TEST_SIGNING_KEY", "1")
    c = TestClient(create_app(version, tmp_path))
    h = {"x-api-key": "k" * 32}
    assert c.post("/v1/photo-audit", json={}).status_code == 401
    r = c.post("/v1/photo-audit", headers=h, json={"schema_version": "2", "listings": [
        {"vehicle_id": "V1", "photos": [_png(5)]}, {"vehicle_id": "V2", "photos": ["xx"]}]})
    assert r.status_code == 200
    body = r.json()
    assert body["listings"][0]["vehicle_id"] == "V1" and body["listings"][0]["photo_count"] == 1
    assert body["rejected"] == [{"index": 1, "error": "photo is not valid base64"}]


# ----------------------------------------------------------------------------- task export
def test_task_export_is_idempotent_and_skips_holdout(loaded_bundle, world_records):
    from dts.serve.batch import export_tasks
    from dts.serve.service import Scorer

    res = Scorer(loaded_bundle).score(world_records, as_of=AS_OF)
    d = pd.DataFrame(res["decisions"]).assign(as_of=res["as_of"])
    tasks = export_tasks(d)
    assert tasks and len({t["task_id"] for t in tasks}) == len(tasks)
    assert [t["task_id"] for t in export_tasks(d)] == [t["task_id"] for t in tasks]
    ids = {t["decision_id"] for t in tasks}
    held = d.loc[d.decision.isin(["HOLDOUT_NO_ACTION", "MONITOR"]), "decision_id"]
    assert not ids & set(held)
    q = d[d.decision == "QUEUE_FIX"]
    assert sum(len([x for x in s.split(";") if x]) for s in q["tasks"]) == sum(t["type"] in
                                                                              ("RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT")
                                                                              for t in tasks)


# ----------------------------------------------------------------------------- adapters
def test_events_rebuilt_from_daily_snapshots_match_the_source(world_tables):
    from dts.adapters import events_from_snapshots, snapshots_from_events

    v = world_tables["vehicles"].sample(150, random_state=1)
    ev = world_tables["listing_events"][world_tables["listing_events"].vehicle_id.isin(set(v.vehicle_id))]
    snap = snapshots_from_events(v, ev, pd.date_range(ev.event_date.min(), ev.event_date.max()))
    ex = ev[ev.event_type.isin(["SOLD_RETAIL", "WHOLESALED"])].rename(
        columns={"event_date": "exit_date", "event_type": "exit_type"})[["vehicle_id", "exit_date", "exit_type"]]
    listed = ev[ev.event_type == "LISTED"].merge(v[["vehicle_id", "list_date"]], on="vehicle_id")
    re = events_from_snapshots(snap, ex, listed)
    key = lambda d: set(zip(d.vehicle_id, d.event_date, d.event_type.astype(str), d.day_on_lot))  # noqa: E731
    assert key(ev) == key(re)


def test_market_supply_fallback_uses_only_the_past(world_tables):
    from dts.adapters import market_supply_from_inventory

    d = pd.Timestamp("2025-06-01")
    a = market_supply_from_inventory(world_tables["vehicles"], world_tables["listing_events"], [d])
    ev = world_tables["listing_events"]
    b = market_supply_from_inventory(world_tables["vehicles"], ev[ev.event_date < d], [d])
    pd.testing.assert_frame_equal(a, b)
    assert a["market_days_supply"].between(1, 1000).all()


# ----------------------------------------------------------------------------- console helpers
def test_console_live_scoring_helpers(monkeypatch):
    import urllib.request

    path = Path(__file__).resolve().parents[2] / "app_v2" / "console.py"
    monkeypatch.setenv("DTS_CONSOLE_API_URL", "http://scoring.invalid")
    monkeypatch.setenv("DTS_CONSOLE_API_KEY", "c" * 32)
    spec = importlib.util.spec_from_file_location("_console_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}

    class R:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout):
        seen["url"], seen["key"], seen["body"] = req.full_url, req.headers.get("X-api-key"), json.loads(req.data)
        return R(json.dumps({"decisions": [], "rejected": [], "bundle_version": "v"}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    out = mod.call_api("/v1/score", {"schema_version": "2", "records": []})
    assert out["bundle_version"] == "v" and seen["url"] == "http://scoring.invalid/v1/score" and seen["key"] == "c" * 32
    recs = mod.records_from_upload(b"vehicle_id,list_date\nV1,2025-12-01T00:00:00\n", "x.csv")
    assert recs == [{"vehicle_id": "V1", "list_date": "2025-12-01"}]
