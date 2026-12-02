"""Console bundle, safety-boundary, formatting, and Streamlit smoke tests."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.lib import (
    format_days_saved_range,
    plain_edit,
    recompute_discount_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "data" / "console"
DASHBOARD = ROOT / "app" / "dashboard.py"
DECISIONS = (
    "QUEUE_FIX",
    "QUEUE_FIX_AND_REVIEW",
    "FLAG_FOR_MANAGER_REVIEW",
)


def _read_json(name: str) -> dict[str, Any]:
    return json.loads((CONSOLE / name).read_text(encoding="utf-8"))


def _sequence(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, np.ndarray)):
        return list(value)
    return []


def test_export_bundle_and_manifest_are_clean() -> None:
    manifest = _read_json("manifest.json")
    units = pd.read_parquet(CONSOLE / "units.parquet")
    curves = pd.read_parquet(CONSOLE / "survival_curves.parquet")
    counts = manifest["row_counts"]

    assert counts["flagged_vins"] == counts["explanations"] == counts["plans"]
    assert counts["units"] == len(units)
    assert counts["missing_explanation"] == counts["missing_plan"] == 0
    assert counts["survival_curve_units"] == units["vin_id"].nunique()
    checks = manifest["checks"]
    assert checks["every_flagged_vin_has_explanation"]
    assert checks["every_flagged_vin_has_plan"]
    assert checks["no_ground_truth_columns"]
    assert checks["survival_curves_monotone"]
    assert checks["units_below_10_mb"]
    assert checks["survival_curve_max_monotonicity_violation"] == 0.0
    assert manifest["files"]["units.parquet"]["bytes"] < 10 * 1024 * 1024
    forbidden = re.compile(
        r"(^true_|^oracle_|ground.?truth|price_fair_true|^truth_)", re.I
    )
    assert not any(
        forbidden.search(str(column))
        for frame in (units, curves)
        for column in frame.columns
    )
    assert set(units["decision"]).issubset(set(DECISIONS))

    queued = units.loc[units["decision"] == "QUEUE_FIX"]
    assert queued["decision"].notna().all()
    assert queued["fix_narrative"].fillna("").str.strip().ne("").all()
    curves_by_vin = curves.groupby(["vin_id", "curve_type"]).size()
    for row in units.itertuples(index=False):
        vin = row.vin_id
        assert (vin, "before") in curves_by_vin.index
        if _sequence(row.edits):
            assert (vin, "after") in curves_by_vin.index
    assert curves["S_hat"].between(0.0, 1.0).all()
    assert curves.sort_values(["vin_id", "curve_type", "day"]).groupby(
        ["vin_id", "curve_type"]
    )["S_hat"].diff().dropna().le(1e-10).all()


def test_phi_additivity_and_network_gap_groups_are_available() -> None:
    explanations = pd.read_parquet(
        ROOT / "data" / "processed" / "explanations.parquet"
    )
    assert explanations["additivity_max_abs_error"].max() < 1e-8

    gaps = _read_json("network_gaps.json")
    assert "Kaplan-Meier" in gaps["method"]
    assert "computed on synthetic data; not the slide's figures" == gaps["label"]
    assert gaps["region_to_region"]["gap_days"] >= 0.0
    assert gaps["price_band"]["gap_days"] >= 0.0
    assert all(group["n"] >= 30 for group in gaps["make_model_groups_n_at_least_30"]["groups"])


def test_app_and_console_have_no_truth_or_model_loading_paths() -> None:
    sources = [
        *sorted((ROOT / "app").rglob("*.py")),
        *sorted((ROOT / "src" / "console").rglob("*.py")),
    ]
    for path in sources:
        source = path.read_text(encoding="utf-8")
        lowered = source.lower()
        assert "conservative" not in lowered
        assert "will sell" not in lowered
        assert "ground_truth.json" not in lowered
        assert "true_model" not in lowered
        assert "joblib.load" not in lowered
        assert not re.search(r"models[/\\][^\s\"']+\.joblib", lowered)
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "joblib" for alias in node.names)
                assert all("true_model" not in alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert "true_model" not in (node.module or "")


@pytest.mark.parametrize(
    ("rsf", "cox", "expected"),
    [
        (3.4, 3.2, "about 3 days (RSF-Cox)"),
        (10.4, 4.2, "about 4-10 days (RSF-Cox)"),
        (-5.2, -2.4, "about -5 to -2 days (RSF-Cox)"),
    ],
)
def test_days_saved_range_format(rsf: float, cox: float, expected: str) -> None:
    assert format_days_saved_range(rsf, cox) == expected


def test_plain_edit_rounds_feature_values_for_display() -> None:
    assert plain_edit(
        "spec_completeness_pct: 82.48560441783094 -> 90.98560441783094"
    ) == "spec completeness pct 82.5% → 91.0%"
    assert plain_edit("angle_coverage: 3.0 -> 7.0") == "angle coverage 3 → 7"


def test_default_dollar_comparison_matches_stored_bundle_summary() -> None:
    units = pd.read_parquet(CONSOLE / "units.parquet")
    health = _read_json("model_health.json")
    economics = health["economics_assumption"]
    comparable = units.loc[
        (units["decision"] == "QUEUE_FIX")
        & units["discount_cost_usd_rsf"].notna()
    ]
    comparison = recompute_discount_comparison(
        comparable["effort"].astype(float).tolist(),
        comparable["discount_cost_usd_rsf"].astype(float).tolist(),
        float(economics["effort_usd_per_point"]),
    )
    assert comparison["n_comparable"] == economics[
        "n_queue_plans_with_discount_comparison"
    ]
    assert comparison["mean_fix_cost_usd"] == pytest.approx(
        economics["mean_fix_cost_usd_at_default"]
    )
    assert comparison["mean_discount_cost_usd"] == pytest.approx(
        economics["mean_discount_cost_usd"]
    )
    assert comparison["share_fix_cheaper"] == pytest.approx(
        economics["share_fix_cheaper_than_discount_at_default"]
    )
    assert comparison["break_even_mean_usd_per_effort_point"] == pytest.approx(
        economics["break_even_usd_per_effort_point_mean"]
    )


@pytest.mark.parametrize(
    "page",
    (
        "views/overview.py",
        "views/stalled_queue.py",
        "views/unit_diagnosis.py",
        "views/model_health.py",
    ),
)
def test_app_pages_run_without_exceptions(page: str) -> None:
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    app.switch_page(page).run()
    assert not app.exception


def test_model_health_page_has_calibration_figure() -> None:
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    app.switch_page("views/model_health.py").run()
    assert not app.exception
    assert (ROOT / "docs" / "figures" / "calibration.png").is_file()
    assert not any(
        "calibration figure is unavailable" in warning.value.lower()
        for warning in app.warning
    )


@pytest.mark.parametrize("decision", DECISIONS)
def test_diagnosis_runs_for_each_decision(decision: str) -> None:
    units = pd.read_parquet(CONSOLE / "units.parquet")
    matching = units.loc[units["decision"] == decision, "vin_id"]
    if matching.empty:
        pytest.skip(f"No {decision} unit was produced by this synthetic run.")
    vin = str(matching.iloc[0])
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    app.session_state["selected_vin"] = vin
    app.switch_page("views/unit_diagnosis.py").run()
    assert not app.exception


def test_queue_selection_opens_the_selected_diagnosis() -> None:
    units = pd.read_parquet(CONSOLE / "units.parquet")
    queued = units.loc[units["decision"] == "QUEUE_FIX", "vin_id"]
    if queued.empty:
        pytest.skip("No QUEUE_FIX unit was produced by this synthetic run.")
    vin = str(queued.iloc[0])
    app = AppTest.from_file(str(DASHBOARD), default_timeout=20).run()
    app.switch_page("views/stalled_queue.py").run()
    assert any(
        button.label == "Download QUEUE_FIX tasks as CSV"
        for button in app.get("download_button")
    )
    app.selectbox[0].set_value(vin).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.title[0].value == "Unit Diagnosis"
    assert any(vin in heading.value for heading in app.header)
