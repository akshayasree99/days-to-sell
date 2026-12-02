"""Deterministic synthetic used-car inventory and hidden ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    PROJECT_CONFIG,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from src.common.schema import validate_inventory_df

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SNAPSHOT_DATE = pd.Timestamp(PROJECT_CONFIG.snapshot_date)
WEIBULL_SHAPE = 1.6
SYNTHETIC_REFERENCE_MEDIAN_DAYS = 45.0
NONLINEAR_PRICE_SENSITIVITY_BY_TRIM = {
    "Base": 2.2,
    "Sport": 3.0,
    "Premium": 3.8,
}
NONLINEAR_QUALITY_CURVE_STRENGTH = 4.0
NONLINEAR_ANGLE_QUALITY_INTERACTION = -0.025

MODEL_BASE_PRICE_USD = {
    "Camry": 25_000,
    "Corolla": 20_000,
    "RAV4": 29_000,
    "Civic": 22_000,
    "Accord": 26_000,
    "CR-V": 29_000,
    "Escape": 20_000,
    "F-150": 34_000,
    "Focus": 16_000,
    "Malibu": 19_000,
    "Equinox": 23_000,
    "Silverado": 33_000,
    "Impreza": 21_000,
    "Outback": 28_000,
    "Forester": 26_000,
    "Elantra": 19_000,
    "Sonata": 23_000,
    "Tucson": 25_000,
}
MAKE_PRICE_MULTIPLIER = {
    "Toyota": 1.02,
    "Honda": 1.00,
    "Ford": 0.96,
    "Chevrolet": 0.95,
    "Subaru": 1.01,
    "Hyundai": 0.94,
}
MAKE_MODELS = {
    "Toyota": ("Camry", "Corolla", "RAV4"),
    "Honda": ("Civic", "Accord", "CR-V"),
    "Ford": ("Escape", "F-150", "Focus"),
    "Chevrolet": ("Malibu", "Equinox", "Silverado"),
    "Subaru": ("Impreza", "Outback", "Forester"),
    "Hyundai": ("Elantra", "Sonata", "Tucson"),
}
TRIM_MULTIPLIER = {"Base": 0.90, "Sport": 1.04, "Premium": 1.12}
AGE_LOG_DEPRECIATION_PER_MONTH = 0.004
MILEAGE_LOG_DEPRECIATION_PER_MILE = 0.0000025
PRICE_NOISE_SD = 0.08
PRICE_NOISE_CLIP = (-0.20, 0.25)

TRUE_COEFFICIENTS = {
    "price_position": 3.0,
    "angle_coverage": -0.15,
    "photo_quality_score": -0.75,
    "missing_specs_count": 0.12,
    "has_inspection_report": -0.35,
    "season": {
        "winter": 0.12,
        "spring": -0.04,
        "summer": -0.08,
        "fall": 0.0,
    },
    "region": {
        "Northeast": 0.05,
        "Southeast": -0.02,
        "Midwest": 0.0,
        "Southwest": -0.06,
        "West": 0.03,
    },
}
REFERENCE_FEATURES = {
    "price_position": 0.0,
    "angle_coverage": 5.0,
    "photo_quality_score": 0.70,
    "missing_specs_count": 1.0,
    "has_inspection_report": 1.0,
    "season": "fall",
    "region": "Midwest",
}


def _fair_price_model(
    make: np.ndarray,
    model: np.ndarray,
    trim: np.ndarray,
    age_months: np.ndarray,
    mileage: np.ndarray,
) -> np.ndarray:
    """Compute hidden fair prices using the documented deterministic formula."""
    make_factor = np.array(
        [MAKE_PRICE_MULTIPLIER[value] for value in make],
        dtype=float,
    )
    base = np.array([MODEL_BASE_PRICE_USD[value] for value in model], dtype=float)
    trim_factor = np.array([TRIM_MULTIPLIER[value] for value in trim], dtype=float)
    fair = make_factor * base * trim_factor * np.exp(
        -AGE_LOG_DEPRECIATION_PER_MONTH * age_months
        - MILEAGE_LOG_DEPRECIATION_PER_MILE * mileage
    )
    return np.round(fair, 2)


def _reference_log_effect() -> float:
    coefficients = TRUE_COEFFICIENTS
    return float(
        coefficients["price_position"] * REFERENCE_FEATURES["price_position"]
        + coefficients["angle_coverage"] * REFERENCE_FEATURES["angle_coverage"]
        + coefficients["photo_quality_score"]
        * REFERENCE_FEATURES["photo_quality_score"]
        + coefficients["missing_specs_count"]
        * REFERENCE_FEATURES["missing_specs_count"]
        + coefficients["has_inspection_report"]
        * REFERENCE_FEATURES["has_inspection_report"]
        + coefficients["season"][REFERENCE_FEATURES["season"]]
        + coefficients["region"][REFERENCE_FEATURES["region"]]
    )


def generate_synthetic_inventory(
    n: int = 6_000,
    seed: int = RANDOM_SEED,
    nonlinear: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate inventory plus a separate truth record for later evaluation.

    Sale times follow a Weibull AFT process. The model-visible dataframe never
    receives ``price_fair_true`` or the latent sale time; those values are
    retained only in the returned ground-truth mapping.
    """
    if n <= 0:
        raise ValueError("n must be a positive integer.")
    if int(n) != n:
        raise ValueError("n must be an integer.")

    rng = np.random.default_rng(seed)
    vin_ids = [f"DTS{index:08d}" for index in range(1, n + 1)]
    makes = np.array(list(MAKE_MODELS), dtype=object)[
        rng.integers(0, len(MAKE_MODELS), size=n)
    ]
    models = np.empty(n, dtype=object)
    for make in MAKE_MODELS:
        indices = np.flatnonzero(makes == make)
        choices = MAKE_MODELS[make]
        models[indices] = rng.choice(choices, size=len(indices))
    trims = rng.choice(tuple(TRIM_MULTIPLIER), size=n, p=(0.45, 0.30, 0.25))
    age_months = rng.integers(6, 145, size=n)
    monthly_mileage = np.clip(rng.normal(1_050, 220, size=n), 450, 1_700)
    mileage = np.maximum(
        500,
        (age_months * monthly_mileage + rng.normal(0, 2_500, size=n)).astype(int),
    )
    fair_price = _fair_price_model(makes, models, trims, age_months, mileage)
    price_noise = np.clip(
        rng.normal(0, PRICE_NOISE_SD, size=n),
        PRICE_NOISE_CLIP[0],
        PRICE_NOISE_CLIP[1],
    )
    price_ask = np.round(fair_price * (1 + price_noise), 2)
    price_position = price_ask / fair_price - 1

    photo_count = rng.integers(3, 26, size=n)
    angle_coverage = rng.integers(0, 9, size=n)
    photo_quality_score = rng.beta(4.0, 2.2, size=n)
    brightness = rng.beta(4.0, 3.0, size=n)
    background_clutter = rng.beta(2.0, 5.0, size=n)
    missing_specs_count = rng.binomial(10, 0.25, size=n)
    has_inspection_report = rng.random(n) < 0.30
    has_warranty_info = rng.random(n) < 0.42
    spec_completeness_pct = np.clip(
        100 - 8.5 * missing_specs_count + rng.normal(0, 6, size=n),
        0,
        100,
    )

    seasons = np.array(("winter", "spring", "summer", "fall"), dtype=object)[
        rng.integers(0, 4, size=n)
    ]
    regions = np.array(
        ("Northeast", "Southeast", "Midwest", "Southwest", "West"),
        dtype=object,
    )[rng.integers(0, 5, size=n)]

    coefficients = TRUE_COEFFICIENTS
    log_median_days = (
        np.log(SYNTHETIC_REFERENCE_MEDIAN_DAYS)
        + coefficients["angle_coverage"]
        * (angle_coverage - REFERENCE_FEATURES["angle_coverage"])
        + coefficients["missing_specs_count"]
        * (missing_specs_count - REFERENCE_FEATURES["missing_specs_count"])
        + coefficients["has_inspection_report"]
        * (
            has_inspection_report.astype(float)
            - REFERENCE_FEATURES["has_inspection_report"]
        )
        + np.array([coefficients["season"][value] for value in seasons])
        - coefficients["season"][REFERENCE_FEATURES["season"]]
        + np.array([coefficients["region"][value] for value in regions])
        - coefficients["region"][REFERENCE_FEATURES["region"]]
    )
    if nonlinear:
        quality_reference = float(REFERENCE_FEATURES["photo_quality_score"])
        quality_curve = (
            np.log1p(NONLINEAR_QUALITY_CURVE_STRENGTH * photo_quality_score)
            - np.log1p(NONLINEAR_QUALITY_CURVE_STRENGTH * quality_reference)
        ) / (
            NONLINEAR_QUALITY_CURVE_STRENGTH
            / (1 + NONLINEAR_QUALITY_CURVE_STRENGTH * quality_reference)
        )
        trim_price_sensitivity = np.array(
            [NONLINEAR_PRICE_SENSITIVITY_BY_TRIM[value] for value in trims],
            dtype=float,
        )
        log_median_days += (
            trim_price_sensitivity * price_position
            - 0.75 * quality_curve
            + NONLINEAR_ANGLE_QUALITY_INTERACTION
            * (angle_coverage - REFERENCE_FEATURES["angle_coverage"])
            * (photo_quality_score - quality_reference)
        )
    else:
        log_median_days += (
            coefficients["price_position"] * price_position
            + coefficients["photo_quality_score"]
            * (photo_quality_score - REFERENCE_FEATURES["photo_quality_score"])
        )
    median_days = np.exp(log_median_days)
    weibull_scale = median_days / (np.log(2.0) ** (1.0 / WEIBULL_SHAPE))
    uniforms = np.clip(rng.random(n), np.finfo(float).tiny, 1 - np.finfo(float).eps)
    latent_days = weibull_scale * (-np.log(uniforms)) ** (1.0 / WEIBULL_SHAPE)

    exposure_days = rng.integers(40, 181, size=n)
    sold = latent_days <= exposure_days
    days_on_lot = np.where(sold, np.ceil(latent_days), exposure_days).astype(float)
    list_date = SNAPSHOT_DATE - pd.to_timedelta(exposure_days, unit="D")

    # Display-only mediator: affected by listing quality and time on lot.
    log_views = (
        np.log(2.5)
        + 0.025 * photo_count
        + 0.08 * angle_coverage
        + 0.50 * photo_quality_score
        - 0.09 * missing_specs_count
        + 0.003 * days_on_lot
        + rng.normal(0, 0.25, size=n)
    )
    avg_daily_views = np.round(np.exp(log_views), 2)

    inventory = pd.DataFrame(
        {
            "vin_id": pd.Series(vin_ids, dtype="string"),
            "make": pd.Series(makes, dtype="string"),
            "model": pd.Series(models, dtype="string"),
            "trim": pd.Series(trims, dtype="string"),
            "age_months": age_months.astype(np.int64),
            "mileage": mileage.astype(np.int64),
            "region": pd.Series(regions, dtype="string"),
            "season": pd.Series(seasons, dtype="string"),
            "price_ask": price_ask.astype(np.float64),
            "photo_count": photo_count.astype(np.int64),
            "angle_coverage": angle_coverage.astype(np.int64),
            "photo_quality_score": photo_quality_score.astype(np.float64),
            "brightness": brightness.astype(np.float64),
            "background_clutter": background_clutter.astype(np.float64),
            "missing_specs_count": missing_specs_count.astype(np.int64),
            "has_inspection_report": has_inspection_report.astype(bool),
            "has_warranty_info": has_warranty_info.astype(bool),
            "spec_completeness_pct": spec_completeness_pct.astype(np.float64),
            "avg_daily_views": avg_daily_views.astype(np.float64),
            "list_date": pd.to_datetime(list_date),
            "snapshot_date": pd.Series([SNAPSHOT_DATE] * n, dtype="datetime64[ns]"),
            "days_on_lot": days_on_lot.astype(np.float64),
            "sold": sold.astype(bool),
        }
    )
    validate_inventory_df(inventory)

    ground_truth: dict[str, Any] = {
        "schema_version": 1,
        "seed": int(seed),
        "n": int(n),
        "data_variant": "nonlinear_robustness" if nonlinear else "base",
        "snapshot_date": SNAPSHOT_DATE.date().isoformat(),
        "time_to_sell_model": {
            "family": "Weibull accelerated failure time",
            "weibull_shape": WEIBULL_SHAPE,
            "normal_reference_median_days": SYNTHETIC_REFERENCE_MEDIAN_DAYS,
            "log_median_coefficients": coefficients,
            "reference_features": REFERENCE_FEATURES,
            "nonlinear_terms": (
                {
                    "price_sensitivity_by_trim": NONLINEAR_PRICE_SENSITIVITY_BY_TRIM,
                    "photo_quality_curve_strength": NONLINEAR_QUALITY_CURVE_STRENGTH,
                    "angle_quality_interaction_coefficient": (
                        NONLINEAR_ANGLE_QUALITY_INTERACTION
                    ),
                    "photo_quality_log_curve": (
                        "-0.75 * (log1p(4*q)-log1p(4*0.7)) / "
                        "(4/(1+4*0.7)); diminishing marginal effect"
                    ),
                    "angle_quality_interaction": (
                        f"{NONLINEAR_ANGLE_QUALITY_INTERACTION} * "
                        "(angle_coverage-5) * (photo_quality_score-0.7)"
                    ),
                }
                if nonlinear
                else None
            ),
        },
        "fair_price_model": {
            "currency": "USD",
            "base_price_usd_by_model": MODEL_BASE_PRICE_USD,
            "make_multiplier": MAKE_PRICE_MULTIPLIER,
            "trim_multiplier": TRIM_MULTIPLIER,
            "age_log_depreciation_per_month": AGE_LOG_DEPRECIATION_PER_MONTH,
            "mileage_log_depreciation_per_mile": MILEAGE_LOG_DEPRECIATION_PER_MILE,
            "asking_price_noise": {
                "distribution": "normal, clipped",
                "standard_deviation": PRICE_NOISE_SD,
                "clip": list(PRICE_NOISE_CLIP),
            },
            "price_fair_true_by_vin": {
                vin_id: float(value) for vin_id, value in zip(vin_ids, fair_price)
            },
        },
        "latent_days_to_sell_by_vin": {
            vin_id: float(round(value, 6)) for vin_id, value in zip(vin_ids, latent_days)
        },
        "censoring": {
            "definition": "sold=False; days_on_lot is list-to-snapshot exposure",
            "exposure_days_distribution": "discrete uniform 40..180 inclusive",
            "unsold_count": int((~sold).sum()),
            "censoring_rate": float((~sold).mean()),
        },
    }
    return inventory, ground_truth


def write_synthetic_data(
    n: int = 6_000,
    seed: int = RANDOM_SEED,
    output_dir: Path = DATA_RAW_DIR,
    nonlinear: bool = False,
) -> pd.DataFrame:
    """Generate and write the model-visible parquet and separate truth JSON."""
    inventory, ground_truth = generate_synthetic_inventory(
        n=n,
        seed=seed,
        nonlinear=nonlinear,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "inventory_nonlinear" if nonlinear else "inventory"
    truth_stem = "ground_truth_nonlinear" if nonlinear else "ground_truth"
    inventory_path = output_dir / f"{stem}.parquet"
    truth_path = output_dir / f"{truth_stem}.json"
    inventory.to_parquet(inventory_path, index=False)
    truth_path.write_text(
        json.dumps(ground_truth, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(inventory):,} inventory rows to {inventory_path}")
    print(f"Wrote ground truth to {truth_path}")
    print(f"Observed censoring rate: {(~inventory['sold']).mean():.1%}")
    if nonlinear:
        print("Generated nonlinear robustness-check data (not headline data).")
    return inventory


def main() -> None:
    """CLI entry point: ``python -m src.common.synthetic_data --n 6000``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=6_000, help="number of cars to generate")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="directory for inventory.parquet and ground_truth.json",
    )
    parser.add_argument(
        "--nonlinear",
        action="store_true",
        help="write the separate nonlinear robustness-check dataset",
    )
    args = parser.parse_args()
    write_synthetic_data(
        n=args.n,
        seed=args.seed,
        output_dir=args.output_dir,
        nonlinear=args.nonlinear,
    )


if __name__ == "__main__":
    main()
