"""Load and validate ``config/dts.yaml``.

Business values are written as ``{value: ..., assumption: "..."}`` so every
number a dealer must own carries its justification. ``Config.get`` unwraps
them; a business node without an assumption is refused.
"""

from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(os.environ.get("DTS_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
CONFIG_PATH = PROJECT_ROOT / "config" / "dts.yaml"

_REQUIRED = {
    "simulation": ("seed", "start_date", "snapshot_date", "n_dealers"),
    "detect": ("interval_days", "max_horizon_days", "rmst_horizon_days", "backtest_origins", "gbm"),
    "stall": ("forward_window_days", "no_sale_probability_threshold"),
    "explain": ("n_peers", "groups"),
    "fix": ("min_uplift_lcb", "actions", "holdout_share", "confidence_level"),
    "quality_gate": ("min_c_index", "max_ibs_ratio_to_km", "max_calibration_error_30d"),
    "serving": ("max_batch_rows", "score_chunk_rows"),
}
ACTIONS = ("RESHOOT_PHOTOS", "COMPLETE_SPECS", "ADD_INSPECTION_REPORT")


def _unwrap(node: Any, where: str) -> Any:
    if isinstance(node, dict) and "value" in node:
        if not str(node.get("assumption", "")).strip():
            raise ValueError(f"{where}: business value needs a non-empty 'assumption'.")
        return node["value"]
    return node


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    text: str

    def get(self, *path: str) -> Any:
        node: Any = self.raw
        for key in path:
            if not isinstance(node, dict) or key not in node:
                raise KeyError(f"config key missing: {'.'.join(path)}")
            node = node[key]
        return copy.deepcopy(_unwrap(node, ".".join(path)))

    def section(self, name: str) -> dict[str, Any]:
        return {k: self.get(name, k) for k in self.raw[name]}

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def action_cost(self, action: str) -> float:
        return float(self.get("fix", "actions", action, "cost_usd"))


def _validate(raw: dict[str, Any]) -> None:
    if str(raw.get("schema_version")) != "2":
        raise ValueError("config/dts.yaml: schema_version must be '2'.")
    for section, keys in _REQUIRED.items():
        if section not in raw:
            raise ValueError(f"config/dts.yaml: missing section '{section}'.")
        for key in keys:
            if key not in raw[section]:
                raise ValueError(f"config/dts.yaml: missing {section}.{key}.")
    for action in ACTIONS:
        node = raw["fix"]["actions"].get(action)
        if not node:
            raise ValueError(f"config/dts.yaml: missing fix.actions.{action}.")
        _unwrap(node["cost_usd"], f"fix.actions.{action}.cost_usd")
    for section in ("stall", "fix", "quality_gate"):
        for key, node in raw[section].items():
            _unwrap(node, f"{section}.{key}")
    share = float(_unwrap(raw["fix"]["holdout_share"], "fix.holdout_share"))
    if not 0.0 <= share < 0.5:
        raise ValueError("fix.holdout_share must be in [0, 0.5).")
    thr = float(_unwrap(raw["stall"]["no_sale_probability_threshold"], "stall"))
    if not 0.0 < thr < 1.0:
        raise ValueError("stall.no_sale_probability_threshold must be in (0, 1).")


def load_config(path: Path | None = None, text: str | None = None) -> Config:
    if text is None:
        text = Path(path or CONFIG_PATH).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("config must be a YAML mapping.")
    _validate(raw)
    return Config(raw=raw, text=text)
