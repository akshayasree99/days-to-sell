"""Build per-stall contrastive explanations from out-of-fold Detect scores."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import PROJECT_ROOT
from src.detect.crossfit import (
    CROSSFIT_FEATURES_PATH,
    FOLDS_PATH,
    STALL_FLAGS_OOF_PATH,
    CrossFittedRSF,
)
from src.explain.attribution import GROUPS, attribute_pair, build_hybrid
from src.explain.narrative import render_narrative
from src.explain.peers import PeerSelector

LOGGER = logging.getLogger(__name__)
INVENTORY_PATH = PROJECT_ROOT / "data" / "raw" / "inventory.parquet"
EXPLANATIONS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "explanations.parquet"
EXPLANATIONS_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "explanations.json"
FALLBACK_LOG_PATH = PROJECT_ROOT / "data" / "processed" / "peer_fallbacks.json"


def _peer_method(
    stalled_car: pd.Series,
    peers: pd.DataFrame,
    model: CrossFittedRSF,
) -> tuple[str, bool]:
    fold = int(stalled_car["fold"])
    endpoint_rows = []
    for _, peer in peers.iterrows():
        endpoint_rows.extend(
            [
                build_hybrid(stalled_car, peer, frozenset()),
                build_hybrid(stalled_car, peer, frozenset(GROUPS)),
            ]
        )
    medians = model.predict_with_fold(pd.DataFrame(endpoint_rows), fold, method="median")
    used_rmst = bool(medians["capped"].any())
    return ("rmst" if used_rmst else "median"), used_rmst


def _summarize_feature_drivers(
    stalled_car: pd.Series,
    peers: pd.DataFrame,
    peer_attributions: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    drivers: dict[str, list[dict[str, Any]]] = {}
    for bucket in GROUPS:
        feature_means: dict[str, float] = {}
        for item in peer_attributions:
            for feature, value in item["feature_phi"][bucket].items():
                feature_means.setdefault(feature, 0.0)
                feature_means[feature] += float(value) / len(peer_attributions)
        ranked = sorted(
            feature_means.items(),
            key=lambda item: (-abs(item[1]), item[0]),
        )[:3]
        rows = []
        for feature, phi in ranked:
            if feature in {"has_inspection_report", "has_warranty_info"}:
                count_true = int(peers[feature].astype(bool).sum())
                peer_mean: Any = f"{count_true}/{len(peers)} yes"
            else:
                peer_values = pd.to_numeric(peers[feature], errors="coerce")
                peer_mean = (
                    float(peer_values.mean())
                    if peer_values.notna().all()
                    else str(peers[feature].mode().iloc[0])
                )
            value = stalled_car[feature]
            x_value: Any = value.item() if hasattr(value, "item") else value
            rows.append(
                {
                    "feature": feature,
                    "phi_days": float(phi),
                    "x_value": x_value,
                    "peer_mean": peer_mean,
                }
            )
        drivers[bucket] = rows
    return drivers


def _no_peer_record(stalled: pd.Series, fallback_reason: str | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "vin_id": str(stalled["vin_id"]),
        "fold": int(stalled["fold"]),
        "age": float(stalled["days_on_lot"]),
        "T_hat_x": float(stalled["T_hat"]),
        "T_hat_ref": None,
        "n_peers": 0,
        "best_ref_vin": None,
        "used_fallback": True,
        "fallback_reason": fallback_reason,
        "explanation_available": False,
        "top_bucket": None,
        "peer_agreement": 0.0,
        "peer_consistency": "unavailable",
        "used_rmst": False,
        "top_drivers": {bucket: [] for bucket in GROUPS},
        "peers": [],
    }
    for bucket in GROUPS:
        record[f"phi_{bucket}"] = None
        record[f"phi_{bucket}_std"] = None
    record["narrative"] = render_narrative(record)
    return record


def _consistency_phrase(agreement: float, n_peers: int, max_std: float) -> str:
    if agreement >= 0.8 and max_std <= 5 and n_peers >= 4:
        return "high"
    if agreement >= 0.6 and n_peers >= 3:
        return "moderate"
    return "low"


def run_explanations(
    inventory_path: Path = INVENTORY_PATH,
    *,
    folds_path: Path = FOLDS_PATH,
    feature_predictions_path: Path = CROSSFIT_FEATURES_PATH,
    flags_path: Path = STALL_FLAGS_OOF_PATH,
    output_parquet: Path = EXPLANATIONS_PARQUET_PATH,
    output_json: Path = EXPLANATIONS_JSON_PATH,
) -> dict[str, Any]:
    """Explain every OOF-stalled VIN with matched on-time references."""
    started = time.perf_counter()
    inventory = pd.read_parquet(inventory_path)
    feature_predictions = pd.read_parquet(feature_predictions_path)
    flags = pd.read_parquet(flags_path)
    if not folds_path.is_file():
        raise FileNotFoundError(f"Cross-fit fold map missing: {folds_path}")
    model = CrossFittedRSF.load(folds_path=folds_path)
    prepared = inventory.merge(
        feature_predictions,
        on="vin_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_crossfit"),
    )
    if prepared[["fold", "price_fair_hat", "price_position"]].isna().any().any():
        raise ValueError("Cross-fit fair-value features are missing.")
    flagged_vins = set(flags.loc[flags["stalled"], "vin_id"].astype(str))
    prepared_by_vin = prepared.set_index(prepared["vin_id"].astype(str), drop=False)
    flags_by_vin = flags.set_index(flags["vin_id"].astype(str), drop=False)
    stalled_rows = prepared_by_vin.loc[sorted(flagged_vins)].join(
        flags_by_vin[["S_hat_age", "T_hat", "capped", "stalled"]]
    )
    if set(stalled_rows["vin_id"].astype(str)) != flagged_vins:
        raise ValueError("OOF stall flags contain VINs absent from the source inventory.")
    if stalled_rows.empty:
        raise ValueError("No OOF-stalled vehicles are available to explain.")
    if stalled_rows["sold"].astype(bool).any():
        raise ValueError("The OOF stalled-unit list unexpectedly contains sold cars.")

    peer_selector = PeerSelector(prepared, k=5)
    output_rows: list[dict[str, Any]] = []
    fallback_records: list[dict[str, Any]] = []

    for position, (_, stalled) in enumerate(stalled_rows.iterrows(), start=1):
        selection = peer_selector.select(stalled)
        if selection.used_fallback:
            fallback_records.append(
                {
                    "stalled_vin": selection.stalled_vin,
                    "fallback_reason": selection.fallback_reason,
                    "n_peers": int(len(selection.peers)),
                }
            )
        if selection.peers.empty:
            output_rows.append(_no_peer_record(stalled, selection.fallback_reason))
            continue
        peer_rows = prepared_by_vin.loc[
            selection.peers["vin_id"].astype(str).tolist()
        ].copy()
        peer_rows = peer_rows.reset_index(drop=True)
        method, used_rmst = _peer_method(stalled, peer_rows, model)
        peer_attributions = []
        per_peer: list[dict[str, Any]] = []
        for peer_number, peer in peer_rows.iterrows():
            attribution = attribute_pair(
                stalled,
                peer,
                model,
                include_nested=True,
                method_override=method,
            )
            peer_attributions.append(
                {
                    "group_phi": attribution.group_phi,
                    "feature_phi": attribution.feature_phi,
                }
            )
            peer_meta = selection.peers.iloc[peer_number]
            per_peer.append(
                {
                    "vin_id": str(peer["vin_id"]),
                    "distance": float(peer_meta["peer_distance"]),
                    "used_fallback": selection.used_fallback,
                    "group_phi": attribution.group_phi,
                    "feature_phi": attribution.feature_phi,
                    "T_hat_x": attribution.t_hat_x,
                    "T_hat_ref": attribution.t_hat_ref,
                    "method": attribution.method,
                    "group_additivity_error": attribution.group_additivity_error,
                    "drilldown_additivity_error": attribution.drilldown_additivity_error,
                }
            )
        group_values = {
            bucket: np.array(
                [item["group_phi"][bucket] for item in peer_attributions],
                dtype=float,
            )
            for bucket in GROUPS
        }
        mean_phi = {bucket: float(values.mean()) for bucket, values in group_values.items()}
        phi_std = {
            bucket: float(values.std(ddof=1)) if len(values) > 1 else 0.0
            for bucket, values in group_values.items()
        }
        top_by_peer = [
            max(GROUPS, key=lambda bucket: abs(item["group_phi"][bucket]))
            for item in peer_attributions
        ]
        top_bucket = max(GROUPS, key=lambda bucket: abs(mean_phi[bucket]))
        peer_agreement = float(
            sum(bucket == top_bucket for bucket in top_by_peer) / len(top_by_peer)
        )
        max_std = max(phi_std.values())
        record: dict[str, Any] = {
            "vin_id": str(stalled["vin_id"]),
            "fold": int(stalled["fold"]),
            "age": float(stalled["days_on_lot"]),
            "S_hat_age": float(stalled["S_hat_age"]),
            "T_hat_x": float(np.mean([item["T_hat_x"] for item in per_peer])),
            "T_hat_x_median": float(stalled["T_hat"]),
            "T_hat_ref": float(np.mean([item["T_hat_ref"] for item in per_peer])),
            "used_rmst": used_rmst,
            "n_peers": int(len(peer_rows)),
            "best_ref_vin": str(peer_rows.iloc[0]["vin_id"]),
            "used_fallback": selection.used_fallback,
            "fallback_reason": selection.fallback_reason,
            "explanation_available": True,
            "top_bucket": top_bucket,
            "peer_agreement": peer_agreement,
            "peer_consistency": _consistency_phrase(
                peer_agreement, len(peer_rows), max_std
            ),
            "max_phi_std": float(max_std),
            "top_drivers": _summarize_feature_drivers(
                stalled, peer_rows, peer_attributions
            ),
            "peers": per_peer,
            "additivity_max_abs_error": max(
                item["group_additivity_error"] for item in per_peer
            ),
            "drilldown_max_abs_error": max(
                value
                for item in per_peer
                for value in item["drilldown_additivity_error"].values()
            ),
        }
        for bucket in GROUPS:
            record[f"phi_{bucket}"] = mean_phi[bucket]
            record[f"phi_{bucket}_std"] = phi_std[bucket]
        record["narrative"] = render_narrative(record)
        output_rows.append(record)
        if position % 10 == 0:
            LOGGER.info(
                "Explained %d/%d flagged cars (%.1f sec elapsed)",
                position, len(stalled_rows), time.perf_counter() - started,
            )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    tabular_rows = []
    for record in output_rows:
        flattened = {
            key: value
            for key, value in record.items()
            if key not in {"top_drivers", "peers"}
        }
        for bucket in GROUPS:
            flattened[f"top_drivers_{bucket}_json"] = json.dumps(
                record["top_drivers"].get(bucket, []), allow_nan=False
            )
        flattened["peers_json"] = json.dumps(record["peers"], allow_nan=False)
        tabular_rows.append(flattened)
    pd.DataFrame(tabular_rows).to_parquet(output_parquet, index=False)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(output_rows, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    FALLBACK_LOG_PATH.write_text(
        json.dumps(fallback_records, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    result = {
        "n_flagged": len(stalled_rows),
        "n_explained": sum(bool(row["explanation_available"]) for row in output_rows),
        "n_without_peers": sum(not bool(row["explanation_available"]) for row in output_rows),
        "n_fallbacks": len(fallback_records),
        "runtime_seconds": elapsed,
        "output_parquet": str(output_parquet),
        "output_json": str(output_json),
        "fallback_log": str(FALLBACK_LOG_PATH),
        "max_group_additivity_error": max(
            (
                float(row.get("additivity_max_abs_error", 0.0))
                for row in output_rows
                if row.get("explanation_available")
            ),
            default=0.0,
        ),
        "max_drilldown_additivity_error": max(
            (
                float(row.get("drilldown_max_abs_error", 0.0))
                for row in output_rows
                if row.get("explanation_available")
            ),
            default=0.0,
        ),
    }
    print(json.dumps(result, indent=2))
    return {"summary": result, "records": output_rows}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_explanations()


if __name__ == "__main__":
    main()
