"""Build a read-only console bundle from precomputed Detect/Explain/Fix files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import EFFORT_COST_PER_UNIT, PROJECT_ROOT
from src.detect.console_curves import build_oof_curves
from src.console.health import build_model_health, build_network_gaps, sha256_file
from src.detect.crossfit import (
    CROSSFIT_FEATURES_PATH,
    FOLD_MODEL_DIR,
    STALL_FLAGS_OOF_PATH,
)

INVENTORY_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
EXPLANATIONS_PATH = PROJECT_ROOT / "data" / "processed" / "explanations.parquet"
FIX_PLANS_PATH = PROJECT_ROOT / "data" / "processed" / "fix_plans.parquet"
FIX_PLANS_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "fix_plans.json"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
OOF_STALL_METRICS_PATH = PROJECT_ROOT / "models" / "oof_stall_metrics.json"
FIX_SUMMARY_PATH = PROJECT_ROOT / "models" / "fix_summary.json"
FIX_VALIDATION_PATH = PROJECT_ROOT / "models" / "fix_validation.json"
BENCHMARK_PATH = PROJECT_ROOT / "models" / "fix_benchmark.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "console"
EDIT_PATTERN = re.compile(r"^([a-zA-Z0-9_]+):\s*(.*?)\s*->\s*(.*?)$")
UNIT_COLUMNS = (
    "vin_id", "make", "model", "trim", "region", "season", "age_months",
    "mileage", "price_ask", "price_position", "P_fair_hat", "days_on_lot",
    "aging_bucket", "photo_count", "angle_coverage", "photo_quality_score",
    "brightness", "background_clutter", "missing_specs_count",
    "has_inspection_report", "has_warranty_info", "spec_completeness_pct",
    "S_hat_age", "T_hat", "T_hat_before", "T_hat_after",
    "cox_T_hat_before", "cox_T_hat_after", "decision", "reason",
    "top_bucket", "confidence",
    "edits", "edit_efforts", "effort", "days_saved_rsf", "days_saved_cox",
    "T_target", "peer_agreement", "peer_consistency", "n_peers",
    "phi_photo", "phi_photo_std", "phi_listing", "phi_listing_std",
    "phi_price", "phi_price_std", "phi_other", "phi_other_std",
    "explanation_narrative", "fix_narrative", "used_rmst",
    "explanation_used_rmst",
    "top_drivers_photo", "top_drivers_listing", "top_drivers_price",
    "top_drivers_other", "price_cut_equivalent_pct", "price_cut_label",
    "discount_cost_usd_rsf",
)
FORBIDDEN_COLUMN_PATTERNS = (
    re.compile(r"^true_", re.IGNORECASE),
    re.compile(r"^oracle_", re.IGNORECASE),
    re.compile(r"ground.?truth", re.IGNORECASE),
    re.compile(r"price_fair_true", re.IGNORECASE),
    re.compile(r"^truth_", re.IGNORECASE),
)


def _edit_efforts(edits: list[str] | None) -> list[dict[str, Any]]:
    """Reconstruct displayed effort points from the persisted action edits."""
    rows = []
    for edit in edits or []:
        match = EDIT_PATTERN.fullmatch(str(edit))
        if not match:
            raise ValueError(f"Unrecognized planned edit: {edit!r}")
        feature, old_text, new_text = match.groups()
        if feature not in EFFORT_COST_PER_UNIT or feature in {
            "price_ask", "price_position",
        }:
            raise ValueError(f"Non-editable field found in console fix plan: {feature}")

        def number(text: str) -> float:
            if text == "True":
                return 1.0
            if text == "False":
                return 0.0
            return float(text)

        points = abs(number(new_text) - number(old_text)) * EFFORT_COST_PER_UNIT[feature]
        rows.append(
            {
                "feature": feature,
                "edit": str(edit),
                "effort_points": float(points),
            }
        )
    return rows


def _assert_no_ground_truth_columns(frame: pd.DataFrame) -> None:
    leaked = [
        column
        for column in frame.columns
        if any(pattern.search(str(column)) for pattern in FORBIDDEN_COLUMN_PATTERNS)
    ]
    if leaked:
        raise ValueError(f"Ground-truth-derived columns found in console units: {leaked}")


def build_units() -> tuple[pd.DataFrame, dict[str, int]]:
    """Join flagged, explanation, and plan rows using an explicit display schema."""
    inventory = pd.read_parquet(INVENTORY_PATH)
    flags = pd.read_parquet(STALL_FLAGS_OOF_PATH)
    explanations = pd.read_parquet(EXPLANATIONS_PATH)
    plans = pd.read_parquet(FIX_PLANS_PATH)
    flagged = flags.loc[flags["stalled"].astype(bool)].copy()
    if flagged["vin_id"].duplicated().any():
        raise ValueError("OOF stall flags contain duplicate VINs.")
    explanation_columns = [
        "vin_id", "narrative", "top_bucket", "peer_agreement",
        "peer_consistency", "n_peers", "explanation_available", "used_rmst",
        "phi_photo", "phi_photo_std", "phi_listing", "phi_listing_std",
        "phi_price", "phi_price_std", "phi_other", "phi_other_std",
        "top_drivers_photo_json", "top_drivers_listing_json",
        "top_drivers_price_json", "top_drivers_other_json",
    ]
    plan_columns = [
        "vin_id", "decision", "reason", "confidence", "edits", "effort",
        "days_saved_rsf", "days_saved_cox", "T_target", "T_hat_before",
        "T_hat_after", "cox_T_hat_before", "cox_T_hat_after", "narrative",
        "used_rmst", "price_cut_equivalent_pct", "price_cut_label",
    ]
    join = inventory.merge(
        flagged[
            ["vin_id", "price_fair_hat", "price_position", "S_hat_age", "T_hat"]
        ],
        on="vin_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        explanations[explanation_columns],
        on="vin_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_explanation"),
    ).merge(
        plans[plan_columns],
        on="vin_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_plan"),
    )
    if join["top_bucket"].isna().any() or join["decision"].isna().any():
        raise ValueError("Every flagged VIN must have an explanation and Fix plan.")
    if len(join) != int(flagged["vin_id"].nunique()):
        raise ValueError("Console export row count differs from unique OOF flagged VINs.")

    join["aging_bucket"] = np.select(
        [
            join["days_on_lot"] <= 30,
            join["days_on_lot"] <= 60,
            join["days_on_lot"] <= 90,
        ],
        ["0-30", "31-60", "61-90"],
        default="90+",
    )
    join["P_fair_hat"] = join["price_fair_hat"].astype(float)
    join["discount_cost_usd_rsf"] = (
        join["price_cut_equivalent_pct"].astype(float)
        * join["price_ask"].astype(float)
        / 100.0
    )
    join.loc[join["price_cut_equivalent_pct"].isna(), "discount_cost_usd_rsf"] = np.nan
    join["explanation_narrative"] = join["narrative"]
    join["fix_narrative"] = join["narrative_plan"]
    join["explanation_used_rmst"] = join["used_rmst"]
    join["used_rmst"] = join["used_rmst_plan"].fillna(False).astype(bool)
    join["edits"] = join["edits"].map(
        lambda value: list(value) if isinstance(value, (list, tuple, np.ndarray)) else []
    )
    join["edit_efforts"] = join["edits"].map(_edit_efforts)
    for _, row in join.iterrows():
        effort_sum = sum(item["effort_points"] for item in row["edit_efforts"])
        if not np.isclose(effort_sum, float(row["effort"]), atol=1e-6, rtol=0.0):
            raise ValueError(
                f"Edit effort does not match the stored plan for VIN {row['vin_id']}."
            )
    for bucket in ("photo", "listing", "price", "other"):
        source = f"top_drivers_{bucket}_json"
        join[f"top_drivers_{bucket}"] = join[source].map(
            lambda value: (
                json.dumps(json.loads(value), allow_nan=False)
                if isinstance(value, str)
                else "[]"
            )
        )
    units = join.loc[:, UNIT_COLUMNS].copy()
    _assert_no_ground_truth_columns(units)
    counts = {
        "flagged_vins": int(flagged["vin_id"].nunique()),
        "explanations": int(explanations["vin_id"].nunique()),
        "plans": int(plans["vin_id"].nunique()),
        "units": int(len(units)),
        "missing_explanation": int(
            units["explanation_narrative"].isna().sum()
        ),
        "missing_plan": int(units["decision"].isna().sum()),
    }
    return units, counts


def _input_paths() -> dict[str, Path]:
    return {
        "inventory": INVENTORY_PATH,
        "stall_flags_oof": STALL_FLAGS_OOF_PATH,
        "crossfit_features": CROSSFIT_FEATURES_PATH,
        "explanations": EXPLANATIONS_PATH,
        "fix_plans_parquet": FIX_PLANS_PATH,
        "fix_plans_json": FIX_PLANS_JSON_PATH,
        "metrics": METRICS_PATH,
        "oof_stall_metrics": OOF_STALL_METRICS_PATH,
        "fix_summary": FIX_SUMMARY_PATH,
        "fix_validation_aggregates": FIX_VALIDATION_PATH,
        "fix_benchmark": BENCHMARK_PATH,
        "folds": PROJECT_ROOT / "data" / "processed" / "folds.parquet",
        **{
            f"rsf_cox_fold_{fold}": FOLD_MODEL_DIR / f"fold_{fold}.joblib"
            for fold in range(5)
        },
    }


def run_export(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Create the console bundle; this is an offline build, not a page callback."""
    inputs = _input_paths()
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Console export inputs are missing; run the documented precompute steps: "
            + ", ".join(missing)
        )
    units, counts = build_units()
    plans = json.loads(FIX_PLANS_JSON_PATH.read_text(encoding="utf-8"))
    curves = build_oof_curves(
        pd.read_parquet(INVENTORY_PATH),
        pd.read_parquet(CROSSFIT_FEATURES_PATH),
        plans,
    )
    _assert_no_ground_truth_columns(units)
    hashes = {
        name: sha256_file(path)
        for name, path in inputs.items()
    }
    health = build_model_health(
        metrics_path=METRICS_PATH,
        oof_stall_metrics_path=OOF_STALL_METRICS_PATH,
        fix_summary_path=FIX_SUMMARY_PATH,
        fix_validation_path=FIX_VALIDATION_PATH,
        benchmark_path=BENCHMARK_PATH,
        explanations_path=EXPLANATIONS_PATH,
        fix_plans_path=FIX_PLANS_PATH,
        input_hashes=hashes,
    )
    gaps = build_network_gaps(INVENTORY_PATH, CROSSFIT_FEATURES_PATH)

    output_dir.mkdir(parents=True, exist_ok=True)
    units_path = output_dir / "units.parquet"
    curves_path = output_dir / "survival_curves.parquet"
    health_path = output_dir / "model_health.json"
    gaps_path = output_dir / "network_gaps.json"
    manifest_path = output_dir / "manifest.json"
    units.to_parquet(units_path, index=False)
    curves.to_parquet(curves_path, index=False)
    health_path.write_text(json.dumps(health, indent=2, allow_nan=False) + "\n")
    gaps_path.write_text(json.dumps(gaps, indent=2, allow_nan=False) + "\n")

    violation = float(
        max(
            (
                max(0.0, float(np.diff(rows["S_hat"].to_numpy(dtype=float)).max()))
                for _, rows in curves.groupby(["vin_id", "curve_type"])
            ),
            default=0.0,
        )
    )
    files = {
        path.name: {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "bytes": int(path.stat().st_size),
        }
        for path in (units_path, curves_path, health_path, gaps_path)
    }
    manifest = {
        "generated_at_utc": health["generated_at_utc"],
        "row_counts": {
            **counts,
            "survival_curves": int(len(curves)),
            "survival_curve_units": int(curves["vin_id"].nunique()),
        },
        "files": files,
        "checks": {
            "every_flagged_vin_has_explanation": counts["missing_explanation"] == 0,
            "every_flagged_vin_has_plan": counts["missing_plan"] == 0,
            "no_ground_truth_columns": True,
            "survival_curve_max_monotonicity_violation": violation,
            "survival_curves_monotone": violation <= 1e-10,
            "units_below_10_mb": bool(units_path.stat().st_size < 10 * 1024 * 1024),
        },
        "input_sha256": hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


if __name__ == "__main__":
    run_export()
