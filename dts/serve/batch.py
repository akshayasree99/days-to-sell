"""Nightly batch scoring and the scale benchmark.

    # score a request-format file (CSV or Parquet; columns = REQUEST_FIELDS)
    python -m dts.serve.batch score --input inventory.parquet --as-of 2026-01-02 --output decisions.parquet

    # score the synthetic tables' on-lot inventory (demo)
    python -m dts.serve.batch demo --as-of 2026-01-01 --output data/v2/demo_decisions.parquet --explain

    # throughput benchmark (writes models/v2/serving_benchmark.json)
    python -m dts.serve.batch benchmark --units 100000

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


def main() -> None:
    ap = argparse.ArgumentParser(description="Days-to-Sell batch scoring")
    ap.add_argument("mode", choices=["score", "demo", "benchmark"])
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
    recs = _read(a.input) if a.mode == "score" else demo_records(a.as_of)
    _write(_score_chunked(Scorer(load_bundle()), recs, a.as_of, a.cycle_id, a.explain), a.output)


if __name__ == "__main__":
    main()
