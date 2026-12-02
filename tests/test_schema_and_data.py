"""Foundation tests for inventory schema and synthetic data generation."""

import json

import numpy as np
import pandas as pd
import pytest

from src.common.config import (
    EDITABLE_NON_PRICE,
    EFFORT_COST_PER_UNIT,
    DETECT_MODEL,
    IMMUTABLE,
    LISTING,
    PHOTO,
    PERMITTED_RANGES,
    PRICE,
    PROJECT_CONFIG,
    T_NORMAL_DAYS,
)
from src.common.schema import to_sksurv_y, validate_inventory_df
from src.common.synthetic_data import generate_synthetic_inventory, write_synthetic_data


def test_generated_inventory_validates_and_has_survival_target() -> None:
    inventory, _ = generate_synthetic_inventory(n=180, seed=3)

    assert validate_inventory_df(inventory) is None
    target = to_sksurv_y(inventory)
    assert target.dtype.names == ("sold", "days_on_lot")
    assert target["sold"].dtype == np.dtype(bool)
    assert target["days_on_lot"].dtype == np.dtype(float)


def test_feature_groups_keep_price_immutable_and_views_display_only() -> None:
    assert DETECT_MODEL == "rsf"
    assert T_NORMAL_DAYS == 80
    assert PHOTO == [
        "photo_count",
        "angle_coverage",
        "photo_quality_score",
        "brightness",
        "background_clutter",
    ]
    assert LISTING == [
        "missing_specs_count",
        "has_inspection_report",
        "has_warranty_info",
        "spec_completeness_pct",
    ]
    assert PRICE == ["price_position"]
    assert IMMUTABLE == [
        "make",
        "model",
        "trim",
        "mileage",
        "age_months",
        "region",
        "season",
        "price_ask",
    ]
    assert EDITABLE_NON_PRICE == [
        "photo_count",
        "angle_coverage",
        "photo_quality_score",
        "missing_specs_count",
        "has_inspection_report",
        "spec_completeness_pct",
    ]
    assert set(EFFORT_COST_PER_UNIT) == set(EDITABLE_NON_PRICE)
    assert set(PERMITTED_RANGES) == set(EDITABLE_NON_PRICE)
    assert "price_ask" not in EDITABLE_NON_PRICE


def test_snapshot_censoring_rate_is_in_expected_band() -> None:
    inventory, _ = generate_synthetic_inventory(n=6_000, seed=42)
    censoring_rate = float((~inventory["sold"]).mean())

    assert 0.25 <= censoring_rate <= 0.45
    assert 0.30 <= censoring_rate <= 0.40


def test_truth_columns_are_not_leaked_to_model_visible_inventory() -> None:
    inventory, truth = generate_synthetic_inventory(n=120, seed=8)

    assert "price_fair_true" not in inventory.columns
    assert "price_position" not in inventory.columns
    assert "price_fair_true_by_vin" in truth["fair_price_model"]
    assert len(truth["fair_price_model"]["price_fair_true_by_vin"]) == len(inventory)
    assert "avg_daily_views" not in EDITABLE_NON_PRICE
    assert "avg_daily_views" not in sum(
        (list(columns) for columns in PROJECT_CONFIG.feature_groups.values()), []
    )

    leaked = inventory.assign(price_fair_true=1.0)
    with pytest.raises(ValueError, match="Ground-truth-only columns"):
        validate_inventory_df(leaked)


def test_schema_reports_out_of_range_editable_feature() -> None:
    inventory, _ = generate_synthetic_inventory(n=100, seed=18)
    inventory.loc[0, "angle_coverage"] = 9

    with pytest.raises(ValueError, match="angle_coverage.*permitted range"):
        validate_inventory_df(inventory)


def test_generation_is_deterministic_for_same_seed() -> None:
    first, first_truth = generate_synthetic_inventory(n=160, seed=22)
    second, second_truth = generate_synthetic_inventory(n=160, seed=22)

    pd.testing.assert_frame_equal(first, second)
    assert first_truth == second_truth


def test_writer_creates_parquet_and_expected_ground_truth_keys(tmp_path) -> None:
    inventory = write_synthetic_data(n=100, seed=5, output_dir=tmp_path)
    parquet_path = tmp_path / "inventory.parquet"
    truth_path = tmp_path / "ground_truth.json"

    assert parquet_path.is_file()
    assert truth_path.is_file()
    pd.testing.assert_frame_equal(pd.read_parquet(parquet_path), inventory)

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    assert {
        "schema_version",
        "seed",
        "n",
        "snapshot_date",
        "time_to_sell_model",
        "fair_price_model",
        "latent_days_to_sell_by_vin",
        "censoring",
    }.issubset(truth)
    assert {
        "price_fair_true_by_vin",
        "base_price_usd_by_model",
        "asking_price_noise",
    }.issubset(truth["fair_price_model"])
    assert truth["time_to_sell_model"]["family"] == "Weibull accelerated failure time"
    assert truth["n"] == len(inventory)


def test_nonlinear_writer_keeps_robustness_data_separate(tmp_path) -> None:
    inventory = write_synthetic_data(
        n=120,
        seed=6,
        output_dir=tmp_path,
        nonlinear=True,
    )

    assert (tmp_path / "inventory_nonlinear.parquet").is_file()
    assert not (tmp_path / "inventory.parquet").exists()
    truth = json.loads((tmp_path / "ground_truth_nonlinear.json").read_text())
    assert truth["data_variant"] == "nonlinear_robustness"
    nonlinear = truth["time_to_sell_model"]["nonlinear_terms"]
    assert nonlinear["price_sensitivity_by_trim"] == {
        "Base": 2.2,
        "Sport": 3.0,
        "Premium": 3.8,
    }
    assert len(inventory) == 120
