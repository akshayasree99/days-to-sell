from __future__ import annotations



from src.common.synthetic_data import generate_synthetic_inventory
import numpy as np

from src.detect.backtest import _calibration, _chronological_split


def test_chronological_split_keeps_later_list_dates_out_of_training():
    inventory, _ = generate_synthetic_inventory(n=300, seed=42)

    train, test, cutoff = _chronological_split(inventory)

    assert train["list_date"].max() < cutoff
    assert test["list_date"].min() >= cutoff
    assert set(train["vin_id"]).isdisjoint(test["vin_id"])
    assert len(train) + len(test) == len(inventory)


def test_calibration_marks_horizons_beyond_followup_not_estimable():
    predictions = np.tile(np.asarray([0.9, 0.7, 0.4]), (100, 1))
    durations = np.linspace(40, 81, 100)
    events = np.ones(100, dtype=bool)

    calibration = _calibration(predictions, durations, events)

    assert all(row["estimable_at_horizon"] for row in calibration["day_30"])
    assert all(row["estimable_at_horizon"] for row in calibration["day_60"])
    assert not any(row["estimable_at_horizon"] for row in calibration["day_90"])
    assert all(row["km_observed_survival"] is None for row in calibration["day_90"])
