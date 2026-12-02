from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.common.real_data_loader import load_inventory
from src.common.schema import COLUMN_ORDER
from src.common.synthetic_data import generate_synthetic_inventory
from src.console.network_gaps import compute_network_gaps


def _write_mapped_inventory(
    tmp_path: Path,
    *,
    n: int = 120,
    include_dealer: bool = True,
) -> tuple[Path, Path, pd.DataFrame]:
    inventory, _ = generate_synthetic_inventory(n=n, seed=27)
    if include_dealer:
        inventory["dealer_id"] = [
            f"dealer-{index % 4}" for index in range(len(inventory))
        ]
    mapping = {column: f"external_{column}" for column in COLUMN_ORDER}
    if include_dealer:
        mapping["dealer_id"] = "external_dealer"
    renamed = inventory.rename(
        columns={canonical: source for canonical, source in mapping.items()}
    )
    input_path = tmp_path / "dealer_inventory.parquet"
    mapping_path = tmp_path / "mapping.yml"
    renamed.to_parquet(input_path, index=False)
    mapping_path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return input_path, mapping_path, inventory


def test_loader_maps_renamed_synthetic_inventory_and_optional_dealer(tmp_path):
    input_path, mapping_path, original = _write_mapped_inventory(tmp_path)

    loaded = load_inventory(input_path, mapping_path, report=False)

    assert tuple(column for column in loaded if column in COLUMN_ORDER) == COLUMN_ORDER
    assert loaded["vin_id"].tolist() == original["vin_id"].tolist()
    assert loaded["dealer_id"].nunique() == 4


def test_loader_prints_missing_source_columns(tmp_path, capsys):
    input_path, mapping_path, _ = _write_mapped_inventory(tmp_path)
    mapping = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
    mapping["vin_id"] = "external_missing_vin"
    mapping_path.write_text(yaml.safe_dump(mapping), encoding="utf-8")

    with pytest.raises(ValueError, match="missing source columns"):
        load_inventory(input_path, mapping_path)
    assert "external_missing_vin" in capsys.readouterr().out


def test_loader_reports_bad_row_index(tmp_path):
    input_path, mapping_path, _ = _write_mapped_inventory(tmp_path, include_dealer=False)
    raw = pd.read_parquet(input_path)
    raw["external_mileage"] = raw["external_mileage"].astype("string")
    raw.loc[17, "external_mileage"] = "invalid-mileage"
    raw.to_parquet(input_path, index=False)

    with pytest.raises(ValueError, match=r"row 17: mileage"):
        load_inventory(input_path, mapping_path, report=False)


def test_network_gaps_reports_dealer_gap_or_no_dimension(tmp_path):
    input_path, mapping_path, original = _write_mapped_inventory(tmp_path)
    loaded = load_inventory(input_path, mapping_path, report=False)
    positions = pd.Series(
        [-0.08, 0.0, 0.08] * (len(loaded) // 3) + [0.0] * (len(loaded) % 3)
    )
    result = compute_network_gaps(loaded, positions)
    assert result["dealer_to_dealer"]["available"] is True
    assert all(row["n"] >= 30 for row in result["dealer_to_dealer"]["groups"])

    no_dealer = original.drop(columns="dealer_id")
    absent = compute_network_gaps(no_dealer, positions)
    assert absent["dealer_to_dealer"]["available"] is False
    assert absent["dealer_to_dealer"]["note"] == "no dealer dimension"
