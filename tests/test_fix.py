"""Focused tests for action enumeration and the Fix decision boundary."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import (
    EDITABLE_NON_PRICE,
    EFFORT_COST_PER_UNIT,
    LOW_EFFORT_MAX,
    MIN_DAYS_SAVED,
    PERMITTED_RANGES,
    TARGET_MODE,
    T_NORMAL_DAYS,
)
from src.common.true_model import true_median_days as common_true_median_days
from src.common.synthetic_data import generate_synthetic_inventory
from src.detect.evaluate import true_median_days as detect_true_median_days
from src.detect.crossfit import (
    CROSSFIT_FEATURES_PATH,
    FOLDS_PATH,
    STALL_FLAGS_OOF_PATH,
    CrossFittedRSF,
)
from src.fix.actions import ActionSpace, PROTECTED_FIELDS
from src.fix.engine import (
    _score_both_models,
    _score_candidates,
    choose_fix_plan,
    target_for_car,
)
from src.fix.narrative import render_fix_narrative

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rmst_rescoring_replaces_prior_model_predictions():
    class StubCrossfit:
        def predict_with_fold(self, rows, fold, *, estimator, method):
            estimate = 55.0 if estimator == "rsf" else 60.0
            return pd.DataFrame(
                {"T_hat": [estimate] * len(rows), "capped": [False] * len(rows)},
                index=rows.index,
            )

    candidates = pd.DataFrame(
        {
            "vin_id": ["VIN-1"],
            "fold": [0],
            "candidate_id": [0],
            "T_hat": [80.0],
            "capped": [True],
            "T_hat_cox": [82.0],
            "capped_cox": [True],
        }
    )

    rescored, _ = _score_both_models(
        StubCrossfit(), candidates, method="rmst"
    )

    assert rescored.loc[0, "T_hat"] == 55.0
    assert rescored.loc[0, "T_hat_cox"] == 60.0


def _toy_candidates(values: list[tuple[float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate_id": index,
                "T_hat": t_hat,
                "T_hat_cox": t_hat,
                "effort": effort,
                "edited_feature_count": edits,
                "edits": [],
            }
            for index, (t_hat, effort, edits) in enumerate(values)
        ]
    )


def test_action_candidates_preserve_protected_fields_and_respect_grid() -> None:
    inventory, _ = generate_synthetic_inventory(n=500, seed=64)
    inventory["price_position"] = np.linspace(-0.15, 0.2, len(inventory))
    space = ActionSpace(inventory)
    car = inventory.loc[~inventory["sold"]].iloc[0]
    candidates = space.enumerate(car)

    assert (candidates["effort"] == 0).sum() == 1
    baseline = candidates.loc[candidates["effort"] == 0].iloc[0]
    assert baseline["edits"] == []
    assert baseline["effort"] == 0
    for _, candidate in candidates.iterrows():
        for field in PROTECTED_FIELDS:
            assert candidate[field] == car[field]
        for field in car.index:
            if field not in EDITABLE_NON_PRICE:
                assert candidate[field] == car[field]
        assert candidate["angle_coverage"] >= car["angle_coverage"]
        assert candidate["photo_quality_score"] >= car["photo_quality_score"]
        assert candidate["photo_count"] >= car["photo_count"]
        assert candidate["missing_specs_count"] <= car["missing_specs_count"]
        assert candidate["photo_quality_score"] >= PERMITTED_RANGES[
            "photo_quality_score"
        ][0]
        assert (
            candidate["photo_quality_score"] <= space.photo_quality_cap + 1e-12
            or candidate["photo_quality_score"] == car["photo_quality_score"]
        )
        assert candidate["angle_coverage"] <= space.max_sold_angle_coverage or (
            candidate["angle_coverage"] == car["angle_coverage"]
        )
        if candidate["angle_coverage"] != car["angle_coverage"]:
            assert candidate["photo_count"] >= candidate["angle_coverage"]
        reduction = car["missing_specs_count"] - candidate["missing_specs_count"]
        if reduction:
            expected = min(
                car["spec_completeness_pct"] + 8.5 * reduction,
                PERMITTED_RANGES["spec_completeness_pct"][1],
            )
            assert candidate["spec_completeness_pct"] == pytest.approx(expected)
        expected_effort = sum(
            abs(float(candidate[field]) - float(car[field]))
            * EFFORT_COST_PER_UNIT[field]
            for field in EDITABLE_NON_PRICE
        )
        assert candidate["effort"] == pytest.approx(expected_effort)


def test_fix_defaults_and_shared_truth_helper_are_preserved() -> None:
    inventory, truth = generate_synthetic_inventory(n=24, seed=201)
    sample = inventory.head(8)
    assert LOW_EFFORT_MAX == 6.0
    assert T_NORMAL_DAYS == 80
    assert TARGET_MODE == "peer_parity"
    pd.testing.assert_series_equal(
        common_true_median_days(sample, truth),
        detect_true_median_days(sample, truth),
    )


def test_review_narrative_is_non_promissory_and_labels_price_context() -> None:
    narrative = render_fix_narrative(
        {
            "decision": "FLAG_FOR_MANAGER_REVIEW",
            "reason": "SAVINGS_BELOW_MIN",
            "T_hat_before": 82,
            "T_hat_after": 80,
            "T_target": 80,
            "days_saved_rsf": 2,
            "effort": 3,
            "edits": ["missing_specs_count: 2 -> 0"],
            "price_cut_equivalent_pct": 4.1,
        }
    )
    assert "predicted" in narrative
    assert "informational" in narrative.lower()
    assert "not a recommendation" in narrative.lower()
    assert "will sell" not in narrative.lower()


def test_solver_matches_brute_force_cheapest_closing_action() -> None:
    candidates = _toy_candidates(
        [
            (120.0, 0.0, 0),
            (80.0, 5.0, 2),
            (80.0, 4.0, 4),
            (70.0, 4.0, 3),
            (79.0, 7.0, 1),
        ]
    )
    expected = min(
        (
            row
            for _, row in candidates.iterrows()
            if row["T_hat"] <= T_NORMAL_DAYS - 3
            and row["effort"] <= LOW_EFFORT_MAX
            and 120.0 - row["T_hat"] >= MIN_DAYS_SAVED
        ),
        key=lambda row: (
            row["effort"],
            -(120.0 - row["T_hat"]),
            row["edited_feature_count"],
        ),
    )
    result = choose_fix_plan(candidates)
    assert result["decision"] == "QUEUE_FIX"
    assert result["candidate"]["candidate_id"] == expected["candidate_id"]


def test_solver_prefers_cheapest_closure_that_meets_minimum_savings() -> None:
    candidates = _toy_candidates(
        [
            (120.0, 0.0, 0),
            (77.0, 1.0, 1),
            (70.0, 4.0, 2),
        ]
    )
    result = choose_fix_plan(candidates, target=80.0, budget=6.0)
    assert result["decision"] == "QUEUE_FIX"
    assert result["candidate"]["candidate_id"] == 1


@pytest.mark.parametrize(
    ("values", "target", "budget", "expected_decision", "expected_reason"),
    [
        (
            [(70.0, 0.0, 0), (65.0, 2.0, 1)],
            80.0,
            6.0,
            "FLAG_FOR_MANAGER_REVIEW",
            "NO_MODEL_GAP",
        ),
        (
            [(120.0, 0.0, 0), (75.0, 4.0, 2)],
            80.0,
            6.0,
            "QUEUE_FIX",
            "CLOSING_FIX_WITHIN_BUDGET",
        ),
        (
            [(120.0, 0.0, 0), (100.0, 4.0, 1), (75.0, 7.0, 2)],
            80.0,
            6.0,
            "QUEUE_FIX_AND_REVIEW",
            "PARTIAL_FIX",
        ),
        (
            [(120.0, 0.0, 0), (121.0, 4.0, 1)],
            80.0,
            6.0,
            "FLAG_FOR_MANAGER_REVIEW",
            "NO_FEASIBLE_NON_PRICE_FIX",
        ),
        (
            [(90.0, 0.0, 0), (87.0, 3.0, 1)],
            80.0,
            6.0,
            "FLAG_FOR_MANAGER_REVIEW",
            "SAVINGS_BELOW_MIN",
        ),
        (
            [(120.0, 0.0, 0), (117.0, 4.0, 1), (75.0, 7.0, 2)],
            80.0,
            6.0,
            "FLAG_FOR_MANAGER_REVIEW",
            "EFFORT_ABOVE_BUDGET",
        ),
    ],
)
def test_all_decision_branches(
    values: list[tuple[float, float, int]],
    target: float,
    budget: float,
    expected_decision: str,
    expected_reason: str,
) -> None:
    result = choose_fix_plan(
        _toy_candidates(values),
        target=target,
        budget=budget,
        min_days_saved=MIN_DAYS_SAVED,
    )
    assert result["decision"] == expected_decision
    assert result["reason"] == expected_reason


def test_peer_parity_target_is_mean_of_five_references_capped_at_80() -> None:
    peers = [
        {"vin_id": f"peer-{index}", "T_hat_ref": value}
        for index, value in enumerate([40.0, 50.0, 60.0, 70.0, 80.0])
    ]
    assert target_for_car(
        {"vin_id": "stall-1", "peers_json": json.dumps(peers)}
    ) == pytest.approx(60.0)
    peers[-1]["T_hat_ref"] = 200.0
    assert target_for_car(
        {"vin_id": "stall-2", "peers_json": json.dumps(peers)}
    ) == pytest.approx(80.0)


def test_models_disagree_queues_for_manager_review() -> None:
    candidates = _toy_candidates([(120.0, 0.0, 0), (75.0, 4.0, 2)])
    candidates.loc[candidates["candidate_id"] == 1, "T_hat_cox"] = 90.0
    result = choose_fix_plan(candidates, target=80, require_cox_agreement=True)
    assert result["decision"] == "QUEUE_FIX_AND_REVIEW"
    assert result["reason"] == "MODELS_DISAGREE"


def test_price_led_review_reason_when_no_nonprice_closure_exists() -> None:
    candidates = _toy_candidates([(120.0, 0.0, 0), (116.0, 4.0, 1)])
    result = choose_fix_plan(candidates, target=80, top_bucket="price")
    assert result["decision"] == "FLAG_FOR_MANAGER_REVIEW"
    assert result["reason"] == "PRICE_LED_NO_NONPRICE_CLOSE"


def test_fix_code_has_no_truth_or_benchmark_decision_dependencies() -> None:
    paths = [
        PROJECT_ROOT / "src/fix/engine.py",
        PROJECT_ROOT / "src/fix/actions.py",
        PROJECT_ROOT / "src/fix/narrative.py",
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                modules = []
            assert not any(module.endswith("true_model") for module in modules)
            if path.name == "engine.py":
                assert not any(module.endswith("benchmark") for module in modules)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "ground_truth.json" not in node.value
    for path in (
        PROJECT_ROOT / "src/fix/narrative.py",
        PROJECT_ROOT / "src/explain/narrative.py",
    ):
        assert "conservative" not in path.read_text(encoding="utf-8").lower()


def test_crossfit_candidate_scoring_uses_the_registered_heldout_fold() -> None:
    required = (FOLDS_PATH, CROSSFIT_FEATURES_PATH, STALL_FLAGS_OOF_PATH)
    if not all(path.is_file() for path in required):
        pytest.skip("Existing cross-fit model artifacts are unavailable.")
    crossfit = CrossFittedRSF.load(folds_path=FOLDS_PATH)
    flags = pd.read_parquet(STALL_FLAGS_OOF_PATH)
    vin = str(flags.loc[flags["stalled"], "vin_id"].iloc[0])
    fold = crossfit.fold_for_vin(vin)
    bundle = crossfit.fold_models[fold]
    assert vin in bundle["validation_vin_ids"]
    assert vin not in bundle["training_vin_ids"]
    assert crossfit._bundle_for(pd.DataFrame({"vin_id": [vin]}), fold) is bundle


def test_five_car_prediction_runtime_smoke() -> None:
    if not all(path.is_file() for path in (FOLDS_PATH, CROSSFIT_FEATURES_PATH, STALL_FLAGS_OOF_PATH)):
        pytest.skip("Existing cross-fit model artifacts are unavailable.")
    inventory = pd.read_parquet(PROJECT_ROOT / "data/raw/inventory.parquet")
    features = pd.read_parquet(CROSSFIT_FEATURES_PATH)
    flags = pd.read_parquet(STALL_FLAGS_OOF_PATH)
    prepared = inventory.merge(features, on="vin_id", validate="one_to_one")
    stalled = (
        prepared.merge(
            flags.loc[flags["stalled"], ["vin_id"]],
            on="vin_id",
            validate="one_to_one",
        )
        .sort_values("vin_id")
        .head(5)
    )
    actions = ActionSpace(prepared)
    candidates = []
    for _, car in stalled.iterrows():
        frame = actions.enumerate(car)
        frame["vin_id"] = str(car["vin_id"])
        frame["fold"] = int(car["fold"])
        frame["candidate_id"] = np.arange(len(frame))
        candidates.append(frame)
    candidate_frame = pd.concat(candidates, ignore_index=True)
    crossfit = CrossFittedRSF.load(folds_path=FOLDS_PATH)
    scored, elapsed = _score_candidates(crossfit, candidate_frame)
    assert len(scored) == len(candidate_frame)
    assert scored["T_hat"].notna().all()
    assert elapsed < 60
