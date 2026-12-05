"""Discrimination ceiling: how well could *any* model rank today's lot?

    python -m dts.sim.ceiling          # writes models/v2/ceiling.json

At each backtest origin, the cars on the lot are ranked by the simulator's
*true* P(retail sale within 30 days) (dealer actions frozen) and scored with
the same Uno C used in the backtest:

* ``with_hidden_demand``      true hazard including each car's unobserved frailty
* ``observable_only``         true hazard without the per-car frailty, i.e. the best
                              any model could do from listing, price, market and
                              dealer information alone (leads are a partial proxy
                              for the frailty, so a model using leads can beat it)

Synthetic only; nothing here is imported by the service.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dts.config import PROJECT_ROOT, load_config

OUT = PROJECT_ROOT / "models" / "v2" / "ceiling.json"


def run(cfg=None, tables=None, oracle=None, out_path=OUT) -> dict:
    from dts.data import load_tables
    from dts.detect import metrics as X
    from dts.features import build_training, inventory_state, residual_outcomes
    from dts.sim.oracle import Oracle

    cfg = cfg or load_config()
    tables = tables or load_tables()
    oracle = oracle or Oracle(cfg)
    horizon = int(cfg.get("detect", "eval_horizon_days"))
    snapshot = pd.Timestamp(cfg.get("simulation", "snapshot_date"))
    rows = []
    for origin in cfg.get("detect", "backtest_origins"):
        c = pd.Timestamp(origin)
        _, ctx, _ = build_training(tables, c)
        inv = inventory_state(tables, c, ctx)
        out = residual_outcomes(tables, inv, c, min(c + pd.Timedelta(days=horizon - 1), snapshot))
        t, e = out["residual_days"].to_numpy(float), out["retail_event"].to_numpy(bool)
        full = oracle.p_sale_within(inv, c, days=30)
        obs = oracle.p_sale_within(inv, c, days=30, vehicle_frailty=False)
        rows.append({"origin": origin, "n": int(len(inv)),
                     "with_hidden_demand": round(X.uno_c(t, e, full, horizon), 4),
                     "observable_only": round(X.uno_c(t, e, obs, horizon), 4)})
        print(rows[-1], flush=True)
    res = {"origins": rows,
           "mean_with_hidden_demand": round(float(np.mean([r["with_hidden_demand"] for r in rows])), 4),
           "mean_observable_only": round(float(np.mean([r["observable_only"] for r in rows])), 4)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
