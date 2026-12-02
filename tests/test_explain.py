"""Focused tests for Explain attribution, peers, and photo heuristics."""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter

from src.common.config import T_NORMAL_DAYS
from src.common.synthetic_data import generate_synthetic_inventory
from src.detect.crossfit import CrossFittedRSF, assign_folds
from src.explain.attribution import (
    GROUPS,
    GROUP_FEATURES,
    _nested_feature_shapley,
    build_hybrid,
    exact_group_shapley,
)
from src.explain.photo_score import score_photo
from src.explain.peers import PeerSelector


def test_group_shapley_additivity_for_twenty_random_contrasts() -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        linear = rng.normal(size=len(GROUPS))
        pair_terms = rng.normal(size=(len(GROUPS), len(GROUPS)))

        def value(mask: int) -> float:
            active = np.array(
                [bool(mask & (1 << index)) for index in range(len(GROUPS))],
                dtype=float,
            )
            interactions = sum(
                pair_terms[left, right] * active[left] * active[right]
                for left in range(len(GROUPS))
                for right in range(left + 1, len(GROUPS))
            )
            return float(12.0 + linear @ active + interactions)

        attributions, error = exact_group_shapley(value)
        expected = value((1 << len(GROUPS)) - 1) - value(0)
        assert error < 1e-6
        assert abs(sum(attributions.values()) - expected) < 1e-6


@pytest.mark.parametrize("bucket", GROUPS)
def test_nested_feature_shapley_sums_to_its_bucket_value(bucket: str) -> None:
    group_values = {}
    for mask in range(1 << len(GROUPS)):
        group_values[mask] = float(
            3.0
            + sum((index + 1.5) * bool(mask & (1 << index)) for index in range(4))
            + 0.4 * bool(mask & 1) * bool(mask & 2)
        )
    bucket_index = GROUPS.index(bucket)
    other_indexes = [index for index in range(4) if index != bucket_index]
    feature_count = len(GROUP_FEATURES[bucket])
    contexts = {}
    for other_mask in range(1 << len(other_indexes)):
        group_mask = sum(
            1 << group_index
            for bit, group_index in enumerate(other_indexes)
            if other_mask & (1 << bit)
        )
        for feature_mask in range(1 << feature_count):
            feature_gain = sum(
                (feature_index + 0.3) * bool(feature_mask & (1 << feature_index))
                for feature_index in range(feature_count)
            )
            interaction = (
                0.2 * feature_gain * bool(group_mask & (1 << ((bucket_index + 1) % 4)))
            )
            contexts[(other_mask, feature_mask)] = (
                group_values[group_mask] + feature_gain + interaction
            )
    # Derive the full-bucket coalition values from the same feature-level function.
    for other_mask in range(1 << len(other_indexes)):
        group_mask = sum(
            1 << group_index
            for bit, group_index in enumerate(other_indexes)
            if other_mask & (1 << bit)
        )
        group_values[group_mask | (1 << bucket_index)] = contexts[
            (other_mask, (1 << feature_count) - 1)
        ]
    feature_values, error = _nested_feature_shapley(bucket, contexts, group_values)
    assert error < 1e-6
    assert abs(sum(feature_values.values()) - (
        sum(
            (
                math.factorial(mask.bit_count())
                * math.factorial(len(GROUPS) - mask.bit_count() - 1)
                / math.factorial(len(GROUPS))
            )
            * (
                group_values[mask | (1 << bucket_index)] - group_values[mask]
            )
            for mask in range(1 << len(GROUPS))
            if not (mask & (1 << bucket_index))
        )
    )) < 1e-6


def test_peer_selection_uses_on_time_exact_trim_peers_when_available() -> None:
    inventory, _ = generate_synthetic_inventory(n=6_000, seed=42)
    on_time = inventory.loc[
        inventory["sold"] & (inventory["days_on_lot"] <= T_NORMAL_DAYS)
    ]
    selector = PeerSelector(inventory)
    selected_car = None
    for _, car in inventory.loc[~inventory["sold"]].iterrows():
        exact = on_time.loc[
            (on_time["make"] == car["make"])
            & (on_time["model"] == car["model"])
            & (on_time["trim"] == car["trim"])
        ]
        if len(exact) >= 5:
            selected_car = car
            break
    assert selected_car is not None
    selected = selector.select(selected_car)

    assert len(selected.peers) == 5
    assert selected.best_ref is not None
    assert not selected.used_fallback
    assert (selected.peers["sold"]).all()
    assert (selected.peers["days_on_lot"] <= T_NORMAL_DAYS).all()
    assert (selected.peers["make"] == selected_car["make"]).all()
    assert (selected.peers["model"] == selected_car["model"]).all()
    assert (selected.peers["trim"] == selected_car["trim"]).all()
    assert not selected.peers["vin_id"].astype(str).eq(str(selected_car["vin_id"])).any()


def test_peer_fallback_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    inventory, _ = generate_synthetic_inventory(n=80, seed=17)
    unsold = inventory.loc[~inventory["sold"]]
    if unsold.empty:
        pytest.skip("Synthetic sample has no unsold vehicles.")
    car = unsold.iloc[0]
    selector = PeerSelector(inventory, k=50)
    with caplog.at_level(logging.WARNING):
        selected = selector.select(car)
    assert selected.used_fallback
    assert "make/model fallback" in caplog.text


def test_fold_routing_rejects_vins_seen_by_the_model() -> None:
    vins = [f"vin-{index}" for index in range(5)]
    fold_by_vin = {vin: index for index, vin in enumerate(vins)}
    fold_models = {
        fold: {
            "fold": fold,
            "training_vin_ids": [vin for vin in vins if vin != vins[fold]],
            "validation_vin_ids": [vins[fold]],
        }
        for fold in range(5)
    }
    crossfit = CrossFittedRSF(fold_by_vin, fold_models)
    assert crossfit._bundle_for(pd.DataFrame({"vin_id": [vins[0]]}), 0)["fold"] == 0
    with pytest.raises(ValueError, match="trained on"):
        crossfit._bundle_for(pd.DataFrame({"vin_id": [vins[1]]}), 0)


def test_fold_assignment_is_stratified_and_independent_of_row_order() -> None:
    inventory, _ = generate_synthetic_inventory(n=400, seed=91)
    original = assign_folds(inventory).set_index("vin_id")["fold"].sort_index()
    shuffled = assign_folds(
        inventory.sample(frac=1.0, random_state=23)
    ).set_index("vin_id")["fold"].sort_index()

    pd.testing.assert_series_equal(original, shuffled)
    assert set(original) == set(range(5))
    for fold in range(5):
        fold_rows = inventory.loc[
            inventory["vin_id"].map(original) == fold
        ]
        assert 0.45 <= fold_rows["sold"].mean() <= 0.75


def test_hybrid_model_inputs_never_edit_or_include_asking_price() -> None:
    inventory, _ = generate_synthetic_inventory(n=12, seed=5)
    frame = inventory.assign(price_position=np.linspace(-0.1, 0.1, len(inventory)))
    x = frame.iloc[0]
    ref = frame.iloc[1]
    price_only_from_x = build_hybrid(x, ref, frozenset({"price"}))
    price_only_from_ref = build_hybrid(x, ref, frozenset())

    assert "price_ask" not in price_only_from_x
    assert "price_ask" not in price_only_from_ref
    assert price_only_from_x["price_position"] == x["price_position"]
    assert price_only_from_ref["price_position"] == ref["price_position"]


def test_photo_score_orders_blurry_sharp_and_dark_bright(tmp_path) -> None:
    checker = (np.indices((96, 96)).sum(axis=0) % 2 * 255).astype(np.uint8)
    sharp_path = tmp_path / "sharp.png"
    blurred_path = tmp_path / "blurred.png"
    dark_path = tmp_path / "dark.png"
    bright_path = tmp_path / "bright.png"
    sharp_image = Image.fromarray(checker, mode="L")
    sharp_image.save(sharp_path)
    sharp_image.filter(ImageFilter.GaussianBlur(radius=3)).save(blurred_path)
    Image.new("L", (32, 32), color=20).save(dark_path)
    Image.new("L", (32, 32), color=230).save(bright_path)

    sharp = score_photo(sharp_path)
    blurred = score_photo(blurred_path)
    dark = score_photo(dark_path)
    bright = score_photo(bright_path)
    assert sharp["quality"] > blurred["quality"]
    assert bright["brightness"] > dark["brightness"]
    assert all(0 <= value <= 1 for score in (sharp, blurred, dark, bright) for value in score.values())
