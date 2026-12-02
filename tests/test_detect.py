"""Focused tests for cross-fitted fair value and survival stall detection."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from sksurv.ensemble import RandomSurvivalForest

from src.common.fair_value import fit_fair_value
from src.common.schema import to_sksurv_y
from src.common.synthetic_data import generate_synthetic_inventory
from src.detect.features import FeaturePipeline
from src.detect.stall import days_saved, detect_stalls, survival_at
from src.detect.train import split_inventory
from src.detect.tune import _random_rsf_configs, tune_models


def test_fair_value_oof_predictions_are_fold_held_out() -> None:
    inventory, _ = generate_synthetic_inventory(n=160, seed=71)
    model = fit_fair_value(inventory)

    oof = model.oof_predict(inventory)
    full_fit = model.predict(inventory)

    assert oof.index.equals(inventory.index)
    assert oof.name == "price_fair_hat"
    assert np.isfinite(oof).all()
    assert not np.allclose(oof.to_numpy(), full_fit.to_numpy())
    assert set(model.feature_columns) == {
        "make",
        "model",
        "trim",
        "age_months",
        "mileage",
        "region",
        "season",
    }


@pytest.mark.parametrize(
    "column",
    [
        "days_on_lot",
        "sold",
        "avg_daily_views",
        "price_fair_true",
        "latent_days_to_sell",
        "true_tau",
        "ground_truth_value",
    ],
)
def test_feature_matrix_rejects_leakage_columns(column: str) -> None:
    with pytest.raises(ValueError, match="Forbidden"):
        FeaturePipeline.validate_feature_matrix(pd.DataFrame({column: [1.0]}))


def test_feature_pipeline_selects_only_features_and_buckets_them() -> None:
    inventory, _ = generate_synthetic_inventory(n=90, seed=2)
    with_position = inventory.assign(price_position=0.0, price_fair_true=1.0)
    pipeline = FeaturePipeline()
    matrix = pipeline.fit_transform(with_position)

    assert "price_fair_true" not in matrix
    assert "days_on_lot" not in matrix
    assert pipeline.bucket_of("angle_coverage") == "photo"
    assert pipeline.bucket_of("spec_completeness_pct") == "listing"
    assert pipeline.bucket_of("price_position") == "price"
    assert pipeline.bucket_of("mileage") == "other"
    assert pipeline.pre_encoding_.shape == (len(inventory), len(matrix.columns))


def test_onehot_feature_pipeline_keeps_unknown_categories_safe() -> None:
    inventory, _ = generate_synthetic_inventory(n=100, seed=17)
    with_position = inventory.assign(price_position=0.0)
    pipeline = FeaturePipeline(encoding="onehot")
    training_matrix = pipeline.fit_transform(with_position.iloc[:80])
    unseen = with_position.iloc[80:].copy()
    unseen.loc[unseen.index[0], "make"] = "Unseen make"
    transformed = pipeline.transform(unseen)

    assert transformed.shape[1] > training_matrix.shape[1] - 5
    assert transformed.columns.equals(training_matrix.columns)
    assert pipeline.pre_encoding_.index.equals(with_position.iloc[:80].index)


def test_random_search_is_bounded_and_covers_both_encodings() -> None:
    configurations = _random_rsf_configs(count=20)

    assert len(configurations) == 20
    assert {item["encoding"] for item in configurations} == {"ordinal", "onehot"}
    assert {item["n_estimators"] for item in configurations} <= {300, 500}
    assert {item["min_samples_leaf"] for item in configurations} <= {3, 5, 8, 15}
    assert {item["min_samples_split"] for item in configurations} <= {10, 20}


def test_tuning_rejects_rows_outside_the_training_partition() -> None:
    inventory, _ = generate_synthetic_inventory(n=180, seed=82)
    training, test = split_inventory(inventory)
    combined = pd.concat([training, test]).sort_index()

    with pytest.raises(ValueError, match="outer training partition"):
        tune_models(
            combined,
            expected_training_indices=training.index,
            rsf_configurations=[],
            cox_alphas=(),
        )


def test_days_saved_is_nonnegative_for_a_known_beneficial_edit() -> None:
    class StepCurve:
        def __init__(self, median: float) -> None:
            self.median = median

        def __call__(self, times: np.ndarray | float) -> np.ndarray:
            return np.where(np.asarray(times) < self.median, 1.0, 0.0)

    class MonotoneSurvivalModel:
        unique_times_ = np.arange(1.0, 101.0)

        def predict_survival_function(self, matrix: pd.DataFrame) -> list[StepCurve]:
            return [
                StepCurve(90.0 - 5.0 * float(value))
                for value in matrix["angle_coverage"]
            ]

    baseline = pd.DataFrame({"angle_coverage": [1.0, 2.0, 3.0]}, index=[4, 5, 6])
    edited = baseline.assign(angle_coverage=baseline["angle_coverage"] + 1)

    saved = days_saved(MonotoneSurvivalModel(), baseline, edited)

    assert (saved >= 0).all()
    assert saved.mean() > 0


def test_rsf_smoke_and_survival_predictions_are_valid() -> None:
    inventory, _ = generate_synthetic_inventory(n=500, seed=42)
    model_frame = inventory.assign(price_position=0.0)
    features = FeaturePipeline()
    matrix = features.fit_transform(model_frame)
    target = to_sksurv_y(inventory)
    model = RandomSurvivalForest(
        n_estimators=300,
        min_samples_leaf=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )

    started = time.perf_counter()
    model.fit(matrix, target)
    elapsed = time.perf_counter() - started
    sample = matrix.iloc[:8]
    horizons = np.linspace(model.unique_times_[0], model.unique_times_[-1], 25)
    curves = survival_at(model, sample, horizons)

    assert elapsed < 60
    assert curves.shape == (len(sample), len(horizons))
    assert np.isfinite(curves).all()
    assert ((curves >= 0) & (curves <= 1)).all()
    assert (np.diff(curves, axis=1) <= 1e-12).all()

    flags = detect_stalls(
        model_frame,
        model_bundle={"model": model, "feature_pipeline": features},
        output_path=None,
    )
    sold_vins = set(inventory.loc[inventory["sold"], "vin_id"].astype(str))
    assert not sold_vins.intersection(flags["vin_id"].astype(str))
    assert set(flags.columns) == {
        "vin_id",
        "age",
        "S_hat_age",
        "T_hat",
        "capped",
        "stalled",
    }
