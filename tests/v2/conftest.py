"""Shared fixtures: a small simulated world and a small signed bundle built from it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make ``dts`` importable when these tests run from another checkout root (e.g. the Tekion suite).
_V2_ROOT = str(Path(__file__).resolve().parents[2])
if _V2_ROOT not in sys.path:
    sys.path.insert(0, _V2_ROOT)

from dts.config import CONFIG_PATH, load_config

TEST_KEY = "dts-test-only-bundle-signing-key-not-a-secret"


def small_config():
    text = CONFIG_PATH.read_text()
    text = text.replace("n_dealers: 40", "n_dealers: 12").replace("n_estimators: 600", "n_estimators: 120")
    text = text.replace("n_estimators: 1000", "n_estimators: 150").replace("placebo_reps: 10", "placebo_reps: 2")
    text = text.replace('backtest_origins: ["2025-05-31", "2025-07-31", "2025-09-30", "2025-10-31"]',
                        'backtest_origins: ["2025-09-30", "2025-10-31"]')
    return load_config(text=text)


@pytest.fixture(scope="session")
def cfg():
    return small_config()


@pytest.fixture(scope="session")
def world_tables(cfg):
    from dts.data import validate_tables
    from dts.sim.simulator import run

    out = run(cfg, seed=7, write=False)
    tables = {k: out[k] for k in ("dealers", "vehicles", "listing_events", "engagement_weekly", "market_supply")}
    for name in ("vehicles", "dealers"):
        for c in tables[name].columns:
            if tables[name][c].dtype == object:
                tables[name][c] = tables[name][c].astype(str)
    validate_tables(tables)
    return tables


@pytest.fixture(scope="session")
def bundle_root(tmp_path_factory, cfg, world_tables):
    import os

    from dts.detect import backtest as BT
    from dts.pipeline import build

    os.environ["DTS_BUNDLE_SIGNING_KEY"] = TEST_KEY
    root = tmp_path_factory.mktemp("bundles")
    bt = BT.run(cfg, world_tables, models=("landmark_cr_gbm", "landmark_pem_gbm", "pem_gbm", "marginal_km"),
                out_path=root / "backtest.json")
    version = build(cfg, world_tables, backtest_result=bt, root=root, promote_bundle=False, placebo_reps=2)
    return root, version


@pytest.fixture()
def signing_key(monkeypatch):
    monkeypatch.setenv("DTS_BUNDLE_SIGNING_KEY", TEST_KEY)
    return TEST_KEY


@pytest.fixture(scope="session")
def loaded_bundle(bundle_root):
    from dts.serve import bundle as B

    root, version = bundle_root
    import os

    os.environ["DTS_BUNDLE_SIGNING_KEY"] = TEST_KEY
    return B.load_bundle(version, root)


@pytest.fixture(scope="session")
def world_records(loaded_bundle, world_tables):
    import pandas as pd

    from dts.features import inventory_state
    from dts.serve.service import records_from_inventory

    inv = inventory_state(world_tables, pd.Timestamp("2026-01-01"), loaded_bundle["context"])
    return records_from_inventory(inv)
