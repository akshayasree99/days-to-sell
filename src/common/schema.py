"""Inventory schema, validation, and scikit-survival target conversion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.config import PERMITTED_RANGES

STRING_COLUMNS = (
    "vin_id",
    "make",
    "model",
    "trim",
    "region",
    "season",
)
INTEGER_COLUMNS = (
    "age_months",
    "mileage",
    "photo_count",
    "angle_coverage",
    "missing_specs_count",
)
FLOAT_COLUMNS = (
    "price_ask",
    "photo_quality_score",
    "brightness",
    "background_clutter",
    "spec_completeness_pct",
    "avg_daily_views",
    "days_on_lot",
)
BOOLEAN_COLUMNS = (
    "has_inspection_report",
    "has_warranty_info",
    "sold",
)
DATETIME_COLUMNS = ("list_date", "snapshot_date")

COLUMN_DTYPES = {
    **{column: "string" for column in STRING_COLUMNS},
    **{column: "int64" for column in INTEGER_COLUMNS},
    **{column: "float64" for column in FLOAT_COLUMNS},
    **{column: "bool" for column in BOOLEAN_COLUMNS},
    **{column: "datetime64[ns]" for column in DATETIME_COLUMNS},
}
COLUMN_ORDER = tuple(COLUMN_DTYPES)
SURVIVAL_EVENT_COLUMN = "sold"
SURVIVAL_TIME_COLUMN = "days_on_lot"
GROUND_TRUTH_COLUMNS = frozenset({"price_fair_true"})


def validate_inventory_df(df: pd.DataFrame) -> None:
    """Validate required inventory columns, dtypes, domains, and censoring.

    Raises a ``TypeError`` for the wrong container or incompatible dtypes, and
    a ``ValueError`` with the offending columns/rows for invalid data.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}.")
    if df.columns.has_duplicates:
        duplicates = df.columns[df.columns.duplicated()].astype(str).tolist()
        raise ValueError(f"Duplicate column names: {duplicates}")
    leaked = sorted(GROUND_TRUTH_COLUMNS & set(df.columns))
    if leaked:
        raise ValueError(
            "Ground-truth-only columns must not be in model-visible inventory: "
            + ", ".join(leaked)
        )

    missing = [column for column in COLUMN_ORDER if column not in df.columns]
    if missing:
        raise ValueError(f"Inventory is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Inventory dataframe must contain at least one row.")

    null_columns = [column for column in COLUMN_ORDER if df[column].isna().any()]
    if null_columns:
        raise ValueError(f"Required inventory columns contain nulls: {', '.join(null_columns)}")

    for column in STRING_COLUMNS:
        values = df[column]
        if not (
            pd.api.types.is_string_dtype(values.dtype)
            or isinstance(values.dtype, pd.CategoricalDtype)
        ):
            raise TypeError(f"{column} must have a string or categorical dtype.")
        if not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain non-empty strings.")
    if df["vin_id"].duplicated().any():
        raise ValueError("vin_id values must be unique.")

    for column in INTEGER_COLUMNS:
        dtype = df[column].dtype
        if not pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            raise TypeError(f"{column} must have an integer dtype.")
    for column in FLOAT_COLUMNS:
        dtype = df[column].dtype
        if not pd.api.types.is_float_dtype(dtype):
            raise TypeError(f"{column} must have a floating-point dtype.")
        values = df[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain only finite numbers.")
    for column in BOOLEAN_COLUMNS:
        if not pd.api.types.is_bool_dtype(df[column].dtype):
            raise TypeError(f"{column} must have a boolean dtype.")
    for column in DATETIME_COLUMNS:
        if not pd.api.types.is_datetime64_any_dtype(df[column].dtype):
            raise TypeError(f"{column} must have a datetime dtype.")

    if (df["age_months"] < 0).any() or (df["mileage"] < 0).any():
        raise ValueError("age_months and mileage must be non-negative.")
    if (df["price_ask"] <= 0).any():
        raise ValueError("price_ask must be greater than zero.")
    for column, bounds in PERMITTED_RANGES.items():
        if column in df and column not in BOOLEAN_COLUMNS:
            values = df[column]
            if ((values < bounds[0]) | (values > bounds[1])).any():
                raise ValueError(
                    f"{column} must be within the permitted range "
                    f"[{bounds[0]}, {bounds[1]}]."
                )
    for column in ("brightness", "background_clutter"):
        if ((df[column] < 0) | (df[column] > 1)).any():
            raise ValueError(f"{column} must be between 0 and 1.")
    if (df["avg_daily_views"] < 0).any():
        raise ValueError("avg_daily_views must be non-negative.")
    if (df["days_on_lot"] <= 0).any():
        raise ValueError("days_on_lot must be greater than zero.")
    if (df["list_date"] > df["snapshot_date"]).any():
        raise ValueError("list_date cannot be after snapshot_date.")

    exposure_days = (df["snapshot_date"] - df["list_date"]).dt.total_seconds() / 86_400
    unsold = ~df["sold"]
    if not np.allclose(
        df.loc[unsold, "days_on_lot"].to_numpy(dtype=float),
        exposure_days.loc[unsold].to_numpy(dtype=float),
    ):
        raise ValueError(
            "For unsold cars, days_on_lot must equal the observed list-to-snapshot "
            "exposure (right-censoring time)."
        )
    if (df.loc[df["sold"], "days_on_lot"] > exposure_days.loc[df["sold"]]).any():
        raise ValueError("A sold car's days_on_lot cannot exceed its snapshot exposure.")


def to_sksurv_y(df: pd.DataFrame) -> np.ndarray:
    """Return scikit-survival's structured ``(event, time)`` target array."""
    validate_inventory_df(df)
    target = np.empty(
        len(df),
        dtype=[(SURVIVAL_EVENT_COLUMN, np.bool_), (SURVIVAL_TIME_COLUMN, np.float64)],
    )
    target[SURVIVAL_EVENT_COLUMN] = df[SURVIVAL_EVENT_COLUMN].to_numpy(dtype=bool)
    target[SURVIVAL_TIME_COLUMN] = df[SURVIVAL_TIME_COLUMN].to_numpy(dtype=float)
    return target
