"""Bundle integrity, the scoring service and the HTTP API, end to end on a small signed bundle."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from dts.features import inventory_state
from dts.serve import bundle as B
from dts.serve.service import Scorer, records_from_inventory, validate_records

AS_OF = "2026-01-01"


@pytest.fixture(scope="module")
def loaded(bundle_root):
    root, version = bundle_root
    return B.load_bundle(version, root)


@pytest.fixture(scope="module")
def records(loaded, world_tables):
    inv = inventory_state(world_tables, pd.Timestamp(AS_OF), loaded["context"])
    return records_from_inventory(inv)


def test_bundle_verifies_and_carries_gates(bundle_root, signing_key):
    root, version = bundle_root
    m = B.verify(version, root)
    assert m["signature"]["alg"] == "HMAC-SHA256" and "checks" in m["gates"]
    assert set(m["effect_gates"]) == {"RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT"}


def test_tampered_bundle_is_refused(bundle_root, signing_key, tmp_path):
    import shutil

    root, version = bundle_root
    shutil.copytree(root / version, tmp_path / version)
    with open(tmp_path / version / "bundle.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(B.BundleError, match="SHA-256"):
        B.load_bundle(version, tmp_path)


def test_rewritten_manifest_is_refused(bundle_root, signing_key, tmp_path):
    import shutil

    root, version = bundle_root
    shutil.copytree(root / version, tmp_path / version)
    m = json.loads((tmp_path / version / "manifest.json").read_text())
    m["gates"]["passed"] = not m["gates"]["passed"]
    (tmp_path / version / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(B.BundleError, match="signature"):
        B.verify(version, tmp_path)


def test_wrong_or_missing_key_is_refused(bundle_root, monkeypatch):
    root, version = bundle_root
    monkeypatch.setenv(B.SIGNING_KEY_ENV, "x" * 40)
    with pytest.raises(B.BundleError, match="signature"):
        B.verify(version, root)
    monkeypatch.delenv(B.SIGNING_KEY_ENV)
    with pytest.raises(B.BundleError, match="must be set"):
        B.verify(version, root)


def test_promotion_requires_passing_gates(bundle_root, signing_key, tmp_path):
    import shutil

    root, version = bundle_root
    shutil.copytree(root / version, tmp_path / version)
    m = json.loads((tmp_path / version / "manifest.json").read_text())
    m["gates"]["passed"] = False
    m["gates"]["checks"]["c_index"]["pass"] = False
    m.pop("signature")
    m["signature"] = {"alg": "HMAC-SHA256", "value": B._signature(m, signing_key.encode())}
    (tmp_path / version / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(B.BundleError, match="not promoted"):
        B.promote(version, tmp_path)
    assert not (tmp_path / "LATEST").exists()


def test_validation_rejects_without_echoing_values():
    secret = "SECRET-VALUE-123"
    good, rej = validate_records([{"vehicle_id": " V1", "dealer_id": secret, "mileage": -5}], pd.Timestamp(AS_OF))
    assert good.empty and rej[0]["index"] == 0
    text = json.dumps(rej)
    assert secret not in text and "-5" not in text and "vehicle_id" in text


def test_scoring_end_to_end(loaded, records):
    out = Scorer(loaded).score(records, as_of=AS_OF, explain=True)
    d = pd.DataFrame(out["decisions"])
    assert len(d) == len(records) and not out["rejected"]
    assert d["p_no_sale_30d"].between(0, 1).all()
    assert set(d["decision"]) <= {"MONITOR", "QUEUE_FIX", "HOLDOUT_NO_ACTION", "REVIEW_PRICE", "REVIEW_OTHER",
                                  "REVIEW_INPUT"}
    assert (d.loc[~d["fix_eligible"], "decision"] == "MONITOR").all()               # below the WATCH tier
    assert not d.loc[~d["stall_flag"], "decision"].isin(["REVIEW_PRICE", "REVIEW_OTHER"]).any()  # reviews only for stalls
    assert (d["p_no_sale_30d"] >= 0).all() and "p_wholesale_30d" in d                # competing-risk outputs
    exp = [e for e in d["explanation"] if e]
    assert exp and all(abs(e["additivity_error"]) < 1e-6 for e in exp if e.get("n_peers"))
    assert d["decision_id"].is_unique


def test_scoring_is_deterministic(loaded, records):
    a = Scorer(loaded).score(records[:50], as_of=AS_OF)
    b = Scorer(loaded).score(records[:50], as_of=AS_OF)
    pd.testing.assert_frame_equal(pd.DataFrame(a["decisions"]), pd.DataFrame(b["decisions"]))


def test_unknown_dealer_goes_to_input_review(loaded, records):
    recs = [dict(r, dealer_id="NEW_DEALER") for r in records]
    d = pd.DataFrame(Scorer(loaded).score(recs, as_of=AS_OF)["decisions"])
    assert not d["decision"].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"]).any()
    assert (d["input_review_flags"].str.contains("UNSEEN_DEALER")).all()


def test_drift_is_detected(loaded, records):
    shifted = [dict(r, market_days_supply=min(r["market_days_supply"] * 3, 999)) for r in records]
    out = Scorer(loaded).score(shifted, as_of=AS_OF)
    if out["drift"]["checked"]:
        assert "market_days_supply" in out["drift"]["alerts"]


@pytest.fixture()
def client(bundle_root, monkeypatch, tmp_path, signing_key):
    from starlette.testclient import TestClient

    from dts.serve.api import create_app

    root, version = bundle_root
    monkeypatch.setattr(B, "BUNDLE_ROOT", root)
    monkeypatch.setenv("DTS_API_KEYS", "k" * 32)
    monkeypatch.setenv("DTS_ALLOW_TEST_SIGNING_KEY", "1")
    return TestClient(create_app(version, tmp_path)), tmp_path


def test_api_refuses_to_start_without_keys_or_with_test_key(bundle_root, monkeypatch, signing_key, tmp_path):
    from dts.serve.api import create_app

    root, version = bundle_root
    monkeypatch.setattr(B, "BUNDLE_ROOT", root)
    monkeypatch.delenv("DTS_API_KEYS", raising=False)
    with pytest.raises(RuntimeError, match="DTS_API_KEYS"):
        create_app(version, tmp_path)
    monkeypatch.setenv("DTS_API_KEYS", "k" * 32)
    monkeypatch.delenv("DTS_ALLOW_TEST_SIGNING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="test signing key"):
        create_app(version, tmp_path)


def test_api_auth_schema_and_scoring(client, records):
    c, data_dir = client
    h = {"x-api-key": "k" * 32}
    assert c.get("/v1/health").json()["status"] == "ok"
    assert c.post("/v1/score", json={}).status_code == 401
    assert c.post("/v1/score", headers=h, json={"schema_version": "1", "as_of": AS_OF, "records": []}).status_code == 422
    r = c.post("/v1/score", headers=h, json={"schema_version": "2", "as_of": AS_OF, "records": records[:30]})
    assert r.status_code == 200 and len(r.json()["decisions"]) == 30
    from dts.serve.store import read_logs

    assert len(read_logs(data_dir)[0]) == 30
    r2 = c.post("/v1/score", headers=h, json={"schema_version": "2", "as_of": AS_OF, "records": records[:30]})
    assert r2.status_code == 200 and len(read_logs(data_dir)[0]) == 30           # retry is idempotent
    dec = r.json()["decisions"][0]
    o = c.post("/v1/outcomes", headers=h, json={"schema_version": "2", "outcomes": [
        {"decision_id": dec["decision_id"], "vehicle_id": dec["vehicle_id"], "outcome": "SOLD_RETAIL", "date": AS_OF},
        {"decision_id": "bad"},
        {"decision_id": dec["decision_id"], "vehicle_id": dec["vehicle_id"], "outcome": "SOLD_RETAIL", "date": "2026-13-45"}]})
    assert o.json() == {"accepted": 1, "rejected_indices": [1, 2]}
    assert c.get("/v1/model-card", headers=h).json()["selected_model"]


def test_monitoring_lift_and_power():
    from dts.serve.monitoring import lift_report

    rng = np.random.default_rng(0)
    n = 20000
    dec = pd.DataFrame({"decision_id": [f"{i:020d}" for i in range(n)], "as_of": "2025-01-01",
                        "decision": np.where(rng.random(n) < 0.1, "HOLDOUT_NO_ACTION", "QUEUE_FIX"),
                        "p_no_sale_30d": 0.7})
    sold = rng.random(n) < np.where(dec["decision"] == "QUEUE_FIX", 0.45, 0.35)
    out = pd.DataFrame({"decision_id": dec["decision_id"][sold], "outcome": "SOLD_RETAIL", "date": "2025-01-10"})
    rep = lift_report(dec, out, "2025-03-01", holdout_share=0.1)
    assert rep["status"] == "measured" and rep["ci95"][0] < 0.10 < rep["ci95"][1]
    assert rep["adjusted"]["ci95"][0] < 0.10 < rep["adjusted"]["ci95"][1]
    assert rep["always_valid"]["cs95"][0] < 0.10 < rep["always_valid"]["cs95"][1]
    assert rep["always_valid"]["excludes_zero"]
    small = lift_report(dec.head(60), out, "2025-03-01")
    assert small["status"] == "underpowered"


def test_regression_adjustment_reduces_variance_and_stays_unbiased():
    from dts.serve.monitoring import lift_report

    rng = np.random.default_rng(1)
    n = 20000
    p_no = rng.uniform(0.1, 0.95, n)                       # an informative forecast
    hold = rng.random(n) < 0.1
    sold = rng.random(n) < (1 - p_no) * 0.9 + np.where(hold, 0.0, 0.05)
    dec = pd.DataFrame({"decision_id": [f"{i:020x}" for i in range(n)], "as_of": "2025-01-01",
                        "decision": np.where(hold, "HOLDOUT_NO_ACTION", "QUEUE_FIX"), "p_no_sale_30d": p_no})
    out = pd.DataFrame({"decision_id": dec["decision_id"][sold], "outcome": "SOLD_RETAIL", "date": "2025-01-10"})
    rep = lift_report(dec, out, "2025-03-01", holdout_share=0.1)
    assert rep["adjusted"]["variance_reduction"] > 0.12
    assert abs(rep["adjusted"]["lift"] - 0.05) < 0.03


def test_store_is_idempotent_and_safe_across_processes(tmp_path):
    import multiprocessing as mp

    from dts.serve.store import DecisionStore, read_logs

    rows = [{"decision_id": f"{i:020x}", "vehicle_id": f"V{i}", "as_of": "2026-01-01", "decision": "MONITOR"}
            for i in range(400)]
    ctx = mp.get_context("spawn")
    for rnd in range(3):                     # fresh file each round: workers race to create it and enable WAL
        d = tmp_path / f"r{rnd}"
        with ctx.Pool(8) as pool:
            pool.starmap(_write_rows, [(str(d), rows[k::4]) for k in range(4)] * 2)   # every row written twice
        dec, _ = read_logs(d)
        assert len(dec) == 400 and dec["decision_id"].is_unique
        assert DecisionStore(d).append("decisions", rows[:5]) == 0


def _write_rows(directory, rows):
    from dts.serve.store import DecisionStore

    DecisionStore(directory).append("decisions", rows)


def test_first_week_cars_are_not_flagged_for_missing_leads(loaded, records):
    from dts.serve.service import build_state, input_review_flags

    df, _ = validate_records([dict(r, leads_last_week=None, leads_mean_to_date=None) for r in records[:40]],
                             pd.Timestamp(AS_OF))
    st = build_state(df, loaded, pd.Timestamp(AS_OF))
    flags = input_review_flags(st, loaded)
    young = st["age_days"] < 7
    assert not flags[young].str.contains("MISSING_LEADS").any()
    assert flags[~young].str.contains("MISSING_LEADS").all()


def test_scoring_ranks_tasks_and_respects_dealer_capacity(loaded, records):
    d = pd.DataFrame(Scorer(loaded).score(records, as_of=AS_OF)["decisions"])
    share = float(loaded["config"].get("fix", "max_queue_share_per_dealer"))
    per = d.groupby("dealer_id").apply(lambda g: g["decision"].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"]).sum()
                                       <= max(int(share * len(g)), 1))
    assert per.all()
    assert d.loc[d["decision"] == "QUEUE_FIX", "priority_rank"].notna().all()
