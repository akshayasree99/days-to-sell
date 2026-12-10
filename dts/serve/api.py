"""HTTP API for Days-to-Sell (Starlette; run with uvicorn).

    DTS_API_KEYS=<comma-separated keys> DTS_BUNDLE_SIGNING_KEY=<key> \\
    DTS_DATA_DIR=/var/lib/dts uvicorn dts.serve.api:app --port 8080 --workers 4

Endpoints
    GET  /v1/health        no auth; bundle version and status
    GET  /v1/model-card    auth; gates, backtest summary, effect diagnostics
    POST /v1/score         auth; {"schema_version": "2", "as_of": "YYYY-MM-DD", "cycle_id"?: str,
                           "explain"?: bool, "records": [...]}
    POST /v1/outcomes      auth; {"schema_version": "2", "outcomes": [{"decision_id", "vehicle_id",
                           "outcome": "SOLD_RETAIL"|"WHOLESALED", "date": "YYYY-MM-DD"}]}
    POST /v1/photo-audit   auth; {"schema_version": "2", "listings": [{"vehicle_id", "photos": [base64, ...]}]}
                           -> photo_count, photo_quality_score, brightness, photo_duplicate_share per listing,
                           measured with the bundle's pinned scorer. /v1/score records may also carry
                           "photos" instead of the photo fields.

Start-up fails closed: no API keys, keys shorter than 24 characters, the public
test signing key (unless ``DTS_ALLOW_TEST_SIGNING_KEY=1``), or a bundle whose
signature or hash does not verify. Errors are logged by exception type only;
422 responses carry only this service's own validation messages. TLS, rate
limiting and SSO belong to the Tekion API gateway in front of this service.
Decisions and outcomes go to a SQLite (WAL) store in ``DTS_DATA_DIR``
(``dts.serve.store``), which is safe with several workers; if it cannot be
written, no decisions are released (503).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import sqlite3
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from dts.serve import bundle as B
from dts.serve.photo_intake import PhotoError, audit_listing_b64
from dts.serve.service import SCHEMA_VERSION, InputError, Scorer
from dts.serve.store import DecisionStore

LOG = logging.getLogger("dts.api")
MAX_BODY_BYTES = 64 * 1024 * 1024
MIN_API_KEY = 24
MAX_AUDIT_LISTINGS = 50
OUTCOMES = ("SOLD_RETAIL", "WHOLESALED")


def _keys() -> list[bytes]:
    keys = [k.strip() for k in os.environ.get("DTS_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        raise RuntimeError("DTS_API_KEYS is not set; refusing to start")
    if any(len(k) < MIN_API_KEY for k in keys):
        raise RuntimeError(f"every API key must be at least {MIN_API_KEY} characters")
    return [k.encode() for k in keys]


def _authorized(request: Request) -> bool:
    got = request.headers.get("x-api-key", "").encode()
    return any(hmac.compare_digest(got, k) for k in request.app.state.keys)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


async def _json(request: Request):
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise InputError("request body too large")
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError("body is not valid JSON") from exc


def _iso_date(v) -> bool:
    from datetime import date

    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True


def health(request: Request) -> JSONResponse:
    s: Scorer = request.app.state.scorer
    return JSONResponse({"status": "ok", "bundle_version": s.version, "schema_version": SCHEMA_VERSION})


def model_card(request: Request) -> JSONResponse:
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, 401)
    path = B.BUNDLE_ROOT / request.app.state.scorer.version / "model_card.json"
    return JSONResponse(_clean(json.loads(path.read_text())))


async def score(request: Request) -> JSONResponse:
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, 401)
    try:
        body = await _json(request)
        if not isinstance(body, dict) or body.get("schema_version") != SCHEMA_VERSION:
            raise InputError(f"schema_version must be '{SCHEMA_VERSION}'")
        records = body.get("records")
        if not isinstance(records, list):
            raise InputError("records must be a list")
        if not isinstance(body.get("as_of"), str):
            raise InputError("as_of (YYYY-MM-DD) is required")
        cycle = body.get("cycle_id")
        if cycle is not None and (not isinstance(cycle, str) or len(cycle) > 32):
            raise InputError("cycle_id must be a short string")
        # CPU-bound: run off the event loop so health checks and other requests are not blocked.
        result = await run_in_threadpool(request.app.state.scorer.score, records, as_of=body["as_of"],
                                         cycle_id=cycle, explain=bool(body.get("explain", False)))
    except InputError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    except Exception as exc:  # noqa: BLE001 - log type only; values may be dealer-confidential
        LOG.error("score_failed type=%s", type(exc).__name__)
        return JSONResponse({"error": "internal error"}, 500)
    try:
        await run_in_threadpool(request.app.state.log.append, "decisions", [
            {"decision_id": d["decision_id"], "vehicle_id": d["vehicle_id"], "dealer_id": d["dealer_id"],
             "as_of": result["as_of"], "cycle_id": result["cycle_id"], "bundle_version": result["bundle_version"],
             "decision": d["decision"], "tasks": d["tasks"], "risk_tier": d.get("risk_tier"),
             "p_no_sale_30d": float(d["p_no_sale_30d"])}
            for d in result["decisions"]])
    except (OSError, sqlite3.Error) as exc:
        LOG.error("decision_log_unavailable type=%s", type(exc).__name__)
        return JSONResponse({"error": "decision log unavailable; no decisions released"}, 503)
    return JSONResponse(_clean(result))


async def outcomes(request: Request) -> JSONResponse:
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, 401)
    try:
        body = await _json(request)
        if not isinstance(body, dict) or body.get("schema_version") != SCHEMA_VERSION:
            raise InputError(f"schema_version must be '{SCHEMA_VERSION}'")
        rows, rejected = [], []
        for i, o in enumerate(body.get("outcomes") or []):
            ok = (isinstance(o, dict) and isinstance(o.get("decision_id"), str) and len(o["decision_id"]) == 20
                  and all(ch in "0123456789abcdef" for ch in o["decision_id"])
                  and isinstance(o.get("vehicle_id"), str) and 0 < len(o["vehicle_id"]) <= 64
                  and o.get("outcome") in OUTCOMES and _iso_date(o.get("date")))
            if ok:
                rows.append({k: o[k] for k in ("decision_id", "vehicle_id", "outcome", "date")})
            else:
                rejected.append(i)
        await run_in_threadpool(request.app.state.log.append, "outcomes", rows)
    except InputError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    except (OSError, sqlite3.Error) as exc:
        LOG.error("outcome_log_unavailable type=%s", type(exc).__name__)
        return JSONResponse({"error": "outcome log unavailable"}, 503)
    return JSONResponse({"accepted": len(rows), "rejected_indices": rejected})


async def photo_audit(request: Request) -> JSONResponse:
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, 401)
    try:
        body = await _json(request)
        if not isinstance(body, dict) or body.get("schema_version") != SCHEMA_VERSION:
            raise InputError(f"schema_version must be '{SCHEMA_VERSION}'")
        listings = body.get("listings")
        if not isinstance(listings, list) or not 0 < len(listings) <= MAX_AUDIT_LISTINGS:
            raise InputError(f"listings must be a list of 1-{MAX_AUDIT_LISTINGS} items")
        scorer = request.app.state.scorer.bundle.get("photo_scorer")

        def run() -> tuple[list, list]:
            results, rejected = [], []
            for i, item in enumerate(listings):
                vid = item.get("vehicle_id") if isinstance(item, dict) else None
                if not isinstance(vid, str) or not 0 < len(vid) <= 64:
                    rejected.append({"index": i, "error": "vehicle_id required"})
                    continue
                try:
                    results.append({"vehicle_id": vid, **audit_listing_b64(item.get("photos"), scorer)})
                except PhotoError as exc:
                    rejected.append({"index": i, "error": str(exc)})
            return results, rejected

        results, rejected = await run_in_threadpool(run)
    except InputError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    except Exception as exc:  # noqa: BLE001
        LOG.error("photo_audit_failed type=%s", type(exc).__name__)
        return JSONResponse({"error": "internal error"}, 500)
    return JSONResponse({"bundle_version": request.app.state.scorer.version, "listings": results, "rejected": rejected})


def create_app(version: str | None = None, data_dir: Path | None = None) -> Starlette:
    keys = _keys()
    if os.environ.get(B.SIGNING_KEY_ENV) == B.TEST_SIGNING_KEY and os.environ.get("DTS_ALLOW_TEST_SIGNING_KEY") != "1":
        raise RuntimeError("refusing to start with the public test signing key")
    scorer = Scorer(B.load_bundle(version))
    app = Starlette(routes=[
        Route("/v1/health", health, methods=["GET"]),
        Route("/v1/model-card", model_card, methods=["GET"]),
        Route("/v1/score", score, methods=["POST"]),
        Route("/v1/outcomes", outcomes, methods=["POST"]),
        Route("/v1/photo-audit", photo_audit, methods=["POST"]),
    ])
    app.state.keys = keys
    app.state.scorer = scorer
    app.state.log = DecisionStore(Path(data_dir or os.environ.get("DTS_DATA_DIR", B.PROJECT_ROOT / "data" / "v2" / "service")))
    LOG.info("dts api started bundle=%s", scorer.version)
    return app


def __getattr__(name):  # lazy ``app`` so importing this module never needs secrets
    if name == "app":
        return create_app()
    raise AttributeError(name)
