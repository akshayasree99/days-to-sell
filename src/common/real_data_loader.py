"""Load dealer inventory through an explicit external-to-canonical YAML mapping."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.common.schema import (
    BOOLEAN_COLUMNS,
    COLUMN_ORDER,
    DATETIME_COLUMNS,
    FLOAT_COLUMNS,
    INTEGER_COLUMNS,
    STRING_COLUMNS,
    validate_inventory_df,
)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Expected CSV or Parquet input, got {path.suffix!r}.")


def _mapping(path: Path) -> dict[str, str]:
    loaded: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in loaded.items()
    ):
        raise ValueError("YAML mapping must be a mapping of canonical to source names.")
    if len(set(loaded.values())) != len(loaded):
        raise ValueError("Each source column may map to only one canonical column.")
    return loaded


def _cast_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[Any, list[str]]]:
    result = frame.copy()
    errors: dict[Any, list[str]] = {}

    def add_error(mask: pd.Series, message: str) -> None:
        for index in result.index[mask.to_numpy(dtype=bool)]:
            errors.setdefault(index, []).append(message)

    for column in STRING_COLUMNS:
        result[column] = result[column].astype("string")
    for column in FLOAT_COLUMNS:
        raw = result[column]
        result[column] = pd.to_numeric(raw, errors="coerce").astype("float64")
        add_error(result[column].isna() & raw.notna(), f"{column}: not numeric")
    for column in INTEGER_COLUMNS:
        raw = result[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        invalid = numeric.isna() & raw.notna()
        fractional = numeric.notna() & ~np.isclose(numeric.fillna(0), np.round(numeric.fillna(0)))
        add_error(invalid | fractional, f"{column}: expected an integer")
        result[column] = numeric.round().astype("Int64")
    for column in BOOLEAN_COLUMNS:
        raw = result[column]
        normalized = raw.map(
            lambda value: (
                True if value is True or str(value).strip().lower() in {"true", "1", "yes"}
                else False if value is False or str(value).strip().lower() in {"false", "0", "no"}
                else pd.NA
            )
        )
        add_error(normalized.isna() & raw.notna(), f"{column}: expected boolean/0/1")
        result[column] = normalized.astype("boolean")
    for column in DATETIME_COLUMNS:
        raw = result[column]
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
        add_error(parsed.isna() & raw.notna(), f"{column}: invalid datetime")
        result[column] = parsed.dt.tz_convert(None)
    if "dealer_id" in result:
        result["dealer_id"] = result["dealer_id"].astype("string")
        invalid_dealer = result["dealer_id"].isna() | result["dealer_id"].str.strip().eq("")
        add_error(invalid_dealer, "dealer_id: must be non-empty when supplied")
    return result, errors


def load_inventory(
    input_path: Path,
    mapping_path: Path,
    *,
    report: bool = True,
) -> pd.DataFrame:
    """Read, map, type-check, and validate inventory; include row-indexed errors."""
    raw = _read_table(input_path)
    column_map = _mapping(mapping_path)
    missing_mappings = sorted(set(COLUMN_ORDER) - set(column_map))
    missing_sources = sorted(
        source for source in column_map.values() if source not in raw.columns
    )
    if missing_mappings or missing_sources:
        message = (
            f"Missing required mappings: {missing_mappings}; "
            f"missing source columns: {missing_sources}"
        )
        if report:
            print(message)
        raise ValueError(message)
    rename = {source: canonical for canonical, source in column_map.items()}
    selected_sources = list(column_map.values())
    mapped = raw.loc[:, selected_sources].rename(columns=rename)
    mapped = mapped.loc[:, [*COLUMN_ORDER, *(["dealer_id"] if "dealer_id" in mapped else [])]]
    mapped, conversion_errors = _cast_columns(mapped)
    # Validate row-wise only after a global validation failure, to keep the happy
    # path efficient while still surfacing source row indices for bad records.
    row_errors = dict(conversion_errors)
    for column in COLUMN_ORDER:
        for index in mapped.index[mapped[column].isna()]:
            row_errors.setdefault(index, []).append(f"{column}: required value missing")
    duplicate_vins = mapped["vin_id"].duplicated(keep=False)
    for index in mapped.index[duplicate_vins]:
        row_errors.setdefault(index, []).append("vin_id: duplicate value")
    if row_errors:
        messages = [
            f"row {index}: {'; '.join(items)}"
            for index, items in sorted(row_errors.items(), key=lambda item: str(item[0]))
        ]
        raise ValueError("Inventory conversion errors:\n" + "\n".join(messages))
    for column in INTEGER_COLUMNS:
        mapped[column] = mapped[column].astype("int64")
    for column in BOOLEAN_COLUMNS:
        mapped[column] = mapped[column].astype("bool")
    try:
        validate_inventory_df(mapped)
    except (TypeError, ValueError) as exc:
        discovered: list[str] = []
        for index in mapped.index:
            try:
                validate_inventory_df(mapped.loc[[index]])
            except (TypeError, ValueError) as row_exc:
                discovered.append(f"row {index}: {row_exc}")
        details = "\n".join(discovered) if discovered else str(exc)
        raise ValueError(f"Inventory validation failed:\n{details}") from exc
    if report:
        dealer_message = (
            f"dealer_id present ({mapped['dealer_id'].nunique()} dealers)"
            if "dealer_id" in mapped
            else "no dealer dimension"
        )
        print(
            f"Validated {len(mapped):,} rows; mapped {len(COLUMN_ORDER)} required "
            f"columns; {dealer_message}."
        )
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frame = load_inventory(args.input, args.mapping)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".csv":
            frame.to_csv(args.output, index=False)
        else:
            frame.to_parquet(args.output, index=False)
        print(f"Wrote {len(frame):,} validated rows to {args.output}")


if __name__ == "__main__":
    main()
