"""Versioned, signed, gated model bundles.

Layout::

    models/v2/bundles/<version>/bundle.joblib
    models/v2/bundles/<version>/manifest.json      sha256 of bundle, gates, metadata, HMAC signature
    models/v2/bundles/LATEST                       version name of the promoted bundle

* The manifest pins the bundle's SHA-256 and is signed with HMAC-SHA256
  (``DTS_BUNDLE_SIGNING_KEY``, >= 32 characters). ``load_bundle`` verifies the
  signature and the hash **before** unpickling. joblib executes code on load:
  only load bundles this pipeline built.
* A bundle freezes the config text it was built with. Editing
  ``config/dts.yaml`` afterwards changes nothing until a new bundle is built.
* ``promote`` moves LATEST only if every Detect gate passed. There is no
  force flag. A Fix task whose effect gates fail is *disabled inside* the
  bundle (the policy never queues it), which fails closed per task.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from dts.config import PROJECT_ROOT, load_config

BUNDLE_ROOT = PROJECT_ROOT / "models" / "v2" / "bundles"
SIGNING_KEY_ENV = "DTS_BUNDLE_SIGNING_KEY"
ALLOW_UNSIGNED_ENV = "DTS_ALLOW_UNSIGNED_BUNDLES"
MIN_KEY = 32
# Public, test-only key for synthetic demo bundles. The API refuses to start with it
# unless DTS_ALLOW_TEST_SIGNING_KEY=1.
TEST_SIGNING_KEY = "dts-test-only-bundle-signing-key-not-a-secret"
BUNDLE_FORMAT = 1
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "scipy", "joblib", "PyYAML")


class BundleError(RuntimeError):
    pass


def _key() -> bytes:
    key = os.environ.get(SIGNING_KEY_ENV, "")
    if len(key) < MIN_KEY:
        raise BundleError(f"{SIGNING_KEY_ENV} must be set to at least {MIN_KEY} characters.")
    return key.encode()


def _signature(manifest: dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "missing"
    return out


def evaluate_gates(card: dict, cfg) -> dict:
    """Detect gates on the latest backtest origin of the selected model."""
    g = cfg.section("quality_gate")
    latest = card["latest_origin"]
    checks = {
        "c_index": {"value": latest["uno_c_tau60"], "limit": g["min_c_index"], "pass": latest["uno_c_tau60"] >= g["min_c_index"]},
        "c_index_beats_km": {"value": round(latest["uno_c_tau60"] - card["km_latest_origin"]["uno_c_tau60"], 4),
                             "limit": 0.02, "pass": latest["uno_c_tau60"] - card["km_latest_origin"]["uno_c_tau60"] >= 0.02},
        "ibs_ratio_to_km": {"value": round(latest["ibs_1_60"] / card["km_latest_origin"]["ibs_1_60"], 4),
                            "limit": g["max_ibs_ratio_to_km"],
                            "pass": latest["ibs_1_60"] / card["km_latest_origin"]["ibs_1_60"] <= g["max_ibs_ratio_to_km"]},
        "calibration_30d": {"value": latest["calibration_mae_30d"], "limit": g["max_calibration_error_30d"],
                            "pass": latest["calibration_mae_30d"] <= g["max_calibration_error_30d"]},
        "interval_coverage": {"value": latest["coverage_80"], "limit": g["min_interval_coverage"],
                              "pass": latest["coverage_80"] >= g["min_interval_coverage"]},
        "d_calibration": {"value": latest["d_calibration_p"], "limit": 0.05, "pass": latest["d_calibration_p"] > 0.05},
        "stall_probability_calibration": {"value": latest["stall_calibration_mae"],
                                          "limit": g["max_stall_calibration_error"],
                                          "pass": latest["stall_calibration_mae"] <= g["max_stall_calibration_error"]},
    }
    return {"checks": checks, "passed": all(c["pass"] for c in checks.values())}


def effect_gates(effect_card: dict, cfg) -> dict:
    lim = float(cfg.get("quality_gate", "max_effect_placebo_abs"))
    out = {}
    for task, c in effect_card.items():
        placebo = abs(c["placebo"]["permutation_effect_mean"])
        overlap = c["diagnostics"]["overlap_share"]
        # The real effect must stand clear of every permuted (null) effect.
        beyond = c["ate"]["effect"] > c["placebo"].get("permutation_effect_max_abs", 0.0)
        ok = placebo <= lim and overlap >= 0.8 and c["diagnostics"]["n_treated"] >= 200 and beyond
        out[task] = {"placebo_abs": round(placebo, 4), "placebo_limit": lim, "overlap_share": overlap,
                     "n_treated": c["diagnostics"]["n_treated"], "ate_beyond_all_placebos": bool(beyond),
                     "placebo_reps": c["placebo"].get("reps"), "enabled": bool(ok)}
    return out


def save_bundle(payload: dict[str, Any], card: dict, *, root: Path | None = None) -> str:
    root = root or BUNDLE_ROOT
    cfg = load_config(text=payload["config_text"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"{stamp}-{payload['data_fingerprint'][:8]}"
    d = root / version
    d.mkdir(parents=True, exist_ok=False)
    path = d / "bundle.joblib"
    joblib.dump({**payload, "version": version, "format": BUNDLE_FORMAT}, path, compress=3)
    manifest = {
        "version": version, "format": BUNDLE_FORMAT, "sha256": _sha256(path),
        "created_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": cfg.digest,
        "data_fingerprint": payload["data_fingerprint"], "as_of": str(payload["as_of"]),
        "python": platform.python_version(), "packages": _versions(),
        "gates": card["gates"], "effect_gates": card["effect_gates"],
    }
    manifest["signature"] = {"alg": "HMAC-SHA256", "value": _signature(manifest, _key())}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    (d / "model_card.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return version


def verify(version: str, root: Path | None = None) -> dict:
    root = root or BUNDLE_ROOT
    d = root / version
    manifest = json.loads((d / "manifest.json").read_text())
    if os.environ.get(ALLOW_UNSIGNED_ENV) != "1":
        sig = (manifest.get("signature") or {}).get("value", "")
        if not sig or not hmac.compare_digest(sig, _signature(manifest, _key())):
            raise BundleError(f"bundle {version}: manifest signature missing or invalid; refusing to load")
    if _sha256(d / "bundle.joblib") != manifest["sha256"]:
        raise BundleError(f"bundle {version}: SHA-256 mismatch; refusing to load")
    return manifest


def load_bundle(version: str | None = None, root: Path | None = None) -> dict:
    root = root or BUNDLE_ROOT
    version = version or latest(root)
    if version is None:
        raise BundleError("no promoted bundle (models/v2/bundles/LATEST missing)")
    manifest = verify(version, root)
    bundle = joblib.load(root / version / "bundle.joblib")
    if bundle.get("version") != version or bundle.get("format") != BUNDLE_FORMAT:
        raise BundleError(f"bundle {version}: content does not match its manifest")
    bundle["manifest"] = manifest
    bundle["config"] = load_config(text=bundle["config_text"])
    return bundle


def latest(root: Path | None = None) -> str | None:
    root = root or BUNDLE_ROOT
    p = root / "LATEST"
    return p.read_text().strip() if p.exists() else None


def promote(version: str, root: Path | None = None) -> None:
    root = root or BUNDLE_ROOT
    manifest = verify(version, root)
    if not manifest["gates"]["passed"]:
        failed = [k for k, v in manifest["gates"]["checks"].items() if not v["pass"]]
        raise BundleError(f"bundle {version} failed Detect gates {failed}; not promoted (no override exists)")
    tmp = root / "LATEST.tmp"
    tmp.write_text(version + "\n")
    tmp.replace(root / "LATEST")
