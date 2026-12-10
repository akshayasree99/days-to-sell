"""Nightly batch scoring and the scale benchmark.

    # score a request-format file (CSV or Parquet; columns = REQUEST_FIELDS)
    python -m dts.serve.batch score --input inventory.parquet --as-of 2026-01-02 --output decisions.parquet

    # score the synthetic tables' on-lot inventory (demo)
    python -m dts.serve.batch demo --as-of 2026-01-01 --output data/v2/demo_decisions.parquet --explain

    # throughput benchmark (writes models/v2/serving_benchmark.json)
    python -m dts.serve.batch benchmark --units 100000

    # dealer task-queue export (one task per queued fix / manager review; idempotent ids)
    python -m dts.serve.batch tasks --input decisions.parquet --output tasks.jsonl

    # photo fields for historical listings, with the same scorer serving uses
    # (manifest columns: vehicle_id, dealer_id, state_date, photo_path)
    python -m dts.serve.batch photo-backfill --input photo_manifest.csv --output photo_fields.parquet

Decisions written by the batch job are *proposals*: ``action_allowed`` is
False on every row until a dealer workflow (Tekion task queue) records an
assignee, mirroring F1's rule that an offline file is never an execution list.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT
from dts.serve.bundle import load_bundle
from dts.serve.service import REQUEST_FIELDS, Scorer, records_from_inventory


def _read(path: Path) -> list[dict]:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [f for f, (_, req) in REQUEST_FIELDS.items() if req and f not in df.columns]
    if missing:
        raise SystemExit(f"input is missing required columns: {missing}")
    df = df[[c for c in REQUEST_FIELDS if c in df.columns]]
    recs = df.astype(object).where(df.notna(), None).to_dict("records")
    for r in recs:
        for f, (kind, _) in REQUEST_FIELDS.items():
            v = r.get(f)
            if v is None:
                continue
            if kind == "date":
                r[f] = str(pd.Timestamp(v).date())
            elif kind == "bool":
                r[f] = bool(v)
            elif kind == "num":
                r[f] = float(v)
            else:
                r[f] = str(v)
    return recs


def _write(result: dict, out: Path) -> None:
    d = pd.DataFrame(result["decisions"])
    d["action_allowed"] = False
    d["execution_note"] = "proposal only: assign through the dealer task queue"
    if "explanation" in d:
        d["explanation"] = d["explanation"].map(lambda e: json.dumps(e) if e else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, index=False) if out.suffix == ".parquet" else d.to_csv(out, index=False)
    meta = {k: v for k, v in result.items() if k not in ("decisions",)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(f"wrote {len(d)} decisions ({d['decision'].value_counts().to_dict()}), {len(result['rejected'])} rejected -> {out}")


def demo_records(as_of: str) -> list[dict]:
    from dts.data import load_tables
    from dts.features import inventory_state

    b = load_bundle()
    tables = load_tables()
    inv = inventory_state(tables, pd.Timestamp(as_of), b["context"])
    ev = tables["listing_events"]
    reshot = set(ev[(ev["event_type"] == "PHOTOS_UPDATED") & (ev["event_date"] < pd.Timestamp(as_of))]["vehicle_id"])
    return records_from_inventory(inv, reshot)


def _score_chunked(scorer: Scorer, recs: list[dict], as_of: str, cycle_id: str | None = None,
                   explain: bool = False, chunk: int = 50_000) -> dict:
    """Score in calls of at most ``chunk`` records (the service's per-request cap)."""
    if not recs:
        raise SystemExit("no records to score")
    parts = [scorer.score(recs[i:i + chunk], as_of=as_of, cycle_id=cycle_id, explain=explain)
             for i in range(0, len(recs), chunk)]
    return {**parts[0], "decisions": [d for p in parts for d in p["decisions"]],
            "rejected": [r for p in parts for r in p["rejected"]]}


def benchmark(units: int, as_of: str, explain_units: int = 2000) -> dict:
    scorer = Scorer(load_bundle())
    base = demo_records(as_of)
    reps = int(np.ceil(units / len(base)))
    recs = [dict(r, vehicle_id=f"{r['vehicle_id']}-{k}") for k in range(reps) for r in base][:units]
    t0 = time.time()
    res = _score_chunked(scorer, recs, as_of)
    t_score = time.time() - t0
    t1 = time.time()
    res_e = scorer.score(recs[:explain_units], as_of=as_of, explain=True)
    t_explain = time.time() - t1
    flagged = sum(d["stall_flag"] for d in res_e["decisions"])
    out = {"units": units, "score_seconds": round(t_score, 1), "units_per_second": round(units / t_score, 0),
           "explain_batch_units": explain_units, "explain_batch_flagged": int(flagged),
           "explain_batch_seconds": round(t_explain, 1),
           "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30 if platform.system() == "Darwin" else 1 << 20), 2),
           "host": {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()},
           "decision_mix": pd.Series([d["decision"] for d in res["decisions"]]).value_counts().to_dict()}
    path = PROJECT_ROOT / "models" / "v2" / "serving_benchmark.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


TASK_ROLE = {"RESHOOT_PHOTOS": "merchandiser", "COMPLETE_SPECS": "merchandiser",
             "ADD_INSPECTION_REPORT": "service_advisor"}
REVIEW_ROLE = {"REVIEW_PRICE": "used_car_manager", "REVIEW_OTHER": "used_car_manager", "REVIEW_INPUT": "data_owner"}
TASK_SCHEMA_VERSION = "dts-task-1"


def export_tasks(decisions: pd.DataFrame, due_days: int = 7) -> list[dict]:
    """Decisions -> task objects for the dealer task queue.

    One task per queued fix (``QUEUE_FIX``) and one manager/data review per
    ``REVIEW_*`` decision. ``task_id`` is a hash of the decision id and the task,
    so re-sending the same nightly file never creates duplicates. HOLDOUT and
    MONITOR rows produce no task (the holdout must stay untouched).
    """
    import hashlib

    out = []
    for r in decisions.to_dict("records"):
        dec = r["decision"]
        as_of = pd.Timestamp(r.get("as_of") or r.get("_as_of"))
        due = str((as_of + pd.Timedelta(days=due_days)).date())
        base = {"schema": TASK_SCHEMA_VERSION, "decision_id": r["decision_id"], "vehicle_id": r["vehicle_id"],
                "dealer_id": r["dealer_id"], "created_for": str(as_of.date()), "due_date": due,
                "risk_tier": r.get("risk_tier"), "p_no_sale_30d": r.get("p_no_sale_30d"),
                "why": (json.loads(r["explanation"]).get("narrative") if isinstance(r.get("explanation"), str)
                        else (r.get("explanation") or {}).get("narrative") if isinstance(r.get("explanation"), dict) else None),
                "action_allowed_after_assignment": True}
        if dec == "QUEUE_FIX":
            for rank, t in enumerate([x for x in str(r.get("tasks") or "").split(";") if x], start=1):
                out.append({**base, "task_id": hashlib.sha256(f"{r['decision_id']}|{t}".encode()).hexdigest()[:20],
                            "type": t, "role": TASK_ROLE.get(t, "merchandiser"),
                            "priority_rank": r.get("priority_rank"), "order_within_unit": rank,
                            "expected_uplift_p_sale_30d": r.get(f"{t}_whatif_uplift"),
                            "causal_lower_bound": r.get(f"{t}_effect_lcb")})
        elif dec in REVIEW_ROLE:
            out.append({**base, "task_id": hashlib.sha256(f"{r['decision_id']}|{dec}".encode()).hexdigest()[:20],
                        "type": dec, "role": REVIEW_ROLE[dec], "reason": r.get("reason") or r.get("input_review_flags")})
    return out


def photo_backfill(manifest: pd.DataFrame, scorer=None) -> pd.DataFrame:
    """Photo fields per (vehicle_id, state_date) from a manifest of photo files.

    Uses the same audit as serving (``dts.serve.photo_intake.audit_photos``), so
    the training history and live scoring measure photos identically. Also
    flags photos reused across a dealer's *other* listings (stock photos).
    """
    from dts.explain.photos import dhash, hamming
    from dts.serve.photo_intake import MAX_PHOTO_BYTES, audit_photos

    need = {"vehicle_id", "dealer_id", "state_date", "photo_path"}
    if not need <= set(manifest.columns):
        raise SystemExit(f"manifest needs columns {sorted(need)}")
    rows, hashes = [], {}
    for (vid, dealer, day), g in manifest.groupby(["vehicle_id", "dealer_id", "state_date"], sort=True):
        photos = []
        for path in g["photo_path"]:
            data = Path(path).read_bytes()
            if len(data) <= MAX_PHOTO_BYTES:
                photos.append(data)
        a = audit_photos(photos, scorer)
        hs = [dhash(p) for p in photos]
        hashes.setdefault(dealer, []).append((vid, hs))
        rows.append({"vehicle_id": vid, "dealer_id": dealer, "state_date": str(pd.Timestamp(day).date()),
                     **{k: a[k] for k in ("photo_count", "photo_quality_score", "brightness", "photo_duplicate_share",
                                          "photo_scorer")}})
    out = pd.DataFrame(rows)
    shared = {}
    for dealer, items in hashes.items():
        for vid, hs in items:
            others = [h for v2, hs2 in items if v2 != vid for h in hs2]
            n = sum(any(hamming(h, o) <= 6 for o in others) for h in hs)
            shared[(dealer, vid)] = n / len(hs) if hs else 0.0
    out["cross_listing_duplicate_share"] = [round(shared.get((d, v), 0.0), 4) for d, v in zip(out["dealer_id"], out["vehicle_id"])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Days-to-Sell batch scoring")
    ap.add_argument("mode", choices=["score", "demo", "benchmark", "tasks", "photo-backfill"])
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "v2" / "demo_decisions.parquet")
    ap.add_argument("--as-of", default="2026-01-01")
    ap.add_argument("--cycle-id")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--units", type=int, default=100_000)
    a = ap.parse_args()
    if a.mode == "benchmark":
        print(json.dumps(benchmark(a.units, a.as_of), indent=2))
        return
    if a.mode == "tasks":
        d = pd.read_parquet(a.input) if a.input.suffix == ".parquet" else pd.read_csv(a.input)
        if "as_of" not in d:
            meta = json.loads(a.input.with_suffix(".meta.json").read_text())
            d["as_of"] = meta["as_of"]
        tasks = export_tasks(d)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text("".join(json.dumps(t, default=float) + "\n" for t in tasks))
        print(f"wrote {len(tasks)} tasks -> {a.output}")
        return
    if a.mode == "photo-backfill":
        m = pd.read_parquet(a.input) if a.input.suffix == ".parquet" else pd.read_csv(a.input)
        out = photo_backfill(m)
        out.to_parquet(a.output, index=False)
        print(f"wrote photo fields for {len(out)} listing states -> {a.output}")
        return
    recs = _read(a.input) if a.mode == "score" else demo_records(a.as_of)
    _write(_score_chunked(Scorer(load_bundle()), recs, a.as_of, a.cycle_id, a.explain), a.output)


if __name__ == "__main__":
    main()
