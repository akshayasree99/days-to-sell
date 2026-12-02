"""Post-hoc aggregate evaluation of the out-of-fold stall rule."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import PROJECT_ROOT, STALL_SURVIVAL_THRESHOLD
from src.common.true_model import true_median_days

INVENTORY_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
FLAGS_PATH = PROJECT_ROOT / "data" / "processed" / "stall_flags_oof.parquet"
TRUTH_PATH = PROJECT_ROOT / "data" / "raw" / "ground_truth.json"
OUTPUT_PATH = PROJECT_ROOT / "models" / "oof_stall_metrics.json"


def run_oof_stall_validation() -> dict[str, object]:
    """Write aggregate-only synthetic truth metrics; never persist per-VIN labels."""
    inventory = pd.read_parquet(INVENTORY_PATH)
    flags = pd.read_parquet(FLAGS_PATH)
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    unsold = inventory.loc[~inventory["sold"].astype(bool)].copy()
    scored = unsold.merge(
        flags[["vin_id", "stalled", "S_hat_age"]],
        on="vin_id",
        how="left",
        validate="one_to_one",
    )
    if scored["stalled"].isna().any() or len(scored) != len(unsold):
        raise ValueError("OOF flags must cover every unsold inventory VIN.")

    median = true_median_days(scored, truth).to_numpy(dtype=float)
    shape = float(truth["time_to_sell_model"]["weibull_shape"])
    age = scored["days_on_lot"].to_numpy(dtype=float)
    true_survival = np.exp(-np.log(2.0) * (age / median) ** shape)
    actual = true_survival < STALL_SURVIVAL_THRESHOLD
    predicted = scored["stalled"].to_numpy(dtype=bool)
    true_positive = int(np.sum(actual & predicted))
    precision = true_positive / int(predicted.sum()) if predicted.any() else 0.0
    recall = true_positive / int(actual.sum()) if actual.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result: dict[str, object] = {
        "synthetic_truth_validation": True,
        "scope": "aggregate OOF stall metrics only; no per-VIN truth labels persisted",
        "threshold": float(STALL_SURVIVAL_THRESHOLD),
        "n_unsold": int(len(unsold)),
        "n_flagged": int(predicted.sum()),
        "flag_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": true_positive,
        "actual_positive": int(actual.sum()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    run_oof_stall_validation()
