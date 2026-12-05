"""Fix policy: which task (if any) to queue for each at-risk unit.

Decisions
    QUEUE_FIX          at least one task clears every gate; tasks listed best first
    HOLDOUT_NO_ACTION  would be QUEUE_FIX, but drawn into this cycle's randomized holdout
                       (no task is assigned, so real lift can be measured)
    REVIEW_PRICE       no task clears the gates and the car is priced above market
    REVIEW_OTHER       no task clears the gates; a manager decides
    MONITOR            not at risk today, or WATCH tier with no task that clears the gates

Fix considers every car with P(no retail sale in 30 d) >= ``fix.eligible_min_p_no_sale``
(WATCH tier and up), not only flagged stalls: tasks are evidence- and ROI-gated, so
the wider net helps more stalling cars without raising alerts. Manager reviews
(REVIEW_*) are raised only for flagged stalls.

A task clears the gates only if, for this car (``fix.gate_mode: hybrid``, the default):
  1. it is applicable (it would change the listing);
  2. the structural model's what-if raises P(retail sale within 30 days) by at
     least ``fix.min_uplift_lcb`` (targeting: which car benefits, by how much);
  3. value x that uplift covers the task's cost; and
  4. the dealer's own history shows the task works for cars like this one: the
     90% lower confidence bound of the causal (AIPW, GATES-quartile) effect is
     above zero (evidence: a guard against model extrapolation and confounded
     associations).

``gate_mode: causal_lcb`` instead requires the causal lower bound itself to
clear ``min_uplift_lcb`` (safer, about half the recall). Both modes were
compared against ground truth on two independent synthetic worlds
(``dts.fix.validate``); the choice of default was made after seeing those
results and is disclosed in ``docs/v2/RESULTS.md``. Price is never changed
automatically.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from dts.fix.actions import TASKS, applicable, overrides


def holdout_draw(vehicle_id: str, cycle_id: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}|{cycle_id}|{vehicle_id}".encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def decision_id(bundle_version: str, vehicle_id: str, as_of: str) -> str:
    return hashlib.sha256(f"{bundle_version}|{vehicle_id}|{as_of}".encode()).hexdigest()[:20]


def structural_what_if(model, state: pd.DataFrame, action: str, horizon: int = 120,
                       window: int = 30, base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(increase in P(retail sale within ``window`` days), expected days saved) from the structural model.
    Pass ``base`` (the no-action curve) to reuse it across tasks."""
    base = model.survival(state, horizon) if base is None else base
    after = model.survival(state, horizon, overrides=overrides(state, action))
    days = np.trapezoid(base, dx=1.0, axis=1) - np.trapezoid(after, dx=1.0, axis=1)
    return base[:, window] - after[:, window], days


def task_qualifies(mode: str, *, applicable_: np.ndarray, whatif: np.ndarray, point: np.ndarray, lcb: np.ndarray,
                   cost: float, value: float, min_uplift: float) -> tuple[np.ndarray, np.ndarray]:
    """The task gate, shared by the service and the synthetic validation. Returns (qualifies, gain)."""
    with np.errstate(invalid="ignore"):
        if mode == "hybrid":
            ok = applicable_ & (whatif >= min_uplift) & (value * whatif >= cost) & (lcb > 0)
            return ok, whatif
        if mode == "causal_lcb":
            ok = applicable_ & (lcb >= min_uplift) & (point >= min_uplift) & (value * lcb >= cost)
            return ok, point
        if mode == "predictive_whatif":       # benchmark only: no causal evidence check
            return applicable_ & (whatif >= min_uplift) & (value * whatif >= cost), whatif
    raise ValueError("fix.gate_mode must be 'hybrid' or 'causal_lcb'")


def plan(state: pd.DataFrame, signals: pd.DataFrame, effects: dict, structural, cfg, *, cycle_id: str,
         reshot: np.ndarray | None = None) -> pd.DataFrame:
    """``state`` and ``signals`` are row-aligned. Returns one decision row per unit."""
    min_lcb = float(cfg.get("fix", "min_uplift_lcb"))
    value = float(cfg.get("fix", "value_of_sale_within_30d_usd"))
    share = float(cfg.get("fix", "holdout_share"))
    salt = str(cfg.get("fix", "holdout_salt"))
    price_thr = float(cfg.get("fix", "price_led_threshold"))
    mode = str(cfg.raw["fix"].get("gate_mode", "hybrid"))
    if mode not in ("hybrid", "causal_lcb"):
        raise ValueError("fix.gate_mode must be 'hybrid' or 'causal_lcb'")
    n = len(state)
    stalled = signals["stall_flag"].to_numpy(bool)
    at_risk = signals["fix_eligible"].to_numpy(bool) | stalled if "fix_eligible" in signals else stalled
    cols: dict[str, np.ndarray] = {}
    qualifies = np.zeros((n, len(TASKS)), bool)
    net = np.full((n, len(TASKS)), -np.inf)
    idx = np.flatnonzero(at_risk)
    sub = state.iloc[idx].reset_index(drop=True)
    base = structural.survival(sub, 120) if len(idx) else None
    for k, task in enumerate(TASKS):
        app = np.zeros(n, bool)
        point = np.full(n, np.nan)
        lcb = np.full(n, np.nan)
        days = np.full(n, np.nan)
        whatif = np.full(n, np.nan)
        if len(idx):
            app[idx] = applicable(sub, task, None if reshot is None else np.asarray(reshot)[idx])
            sc = effects[task].score(sub)
            point[idx], lcb[idx] = sc["effect_point"].to_numpy(), sc["effect_lcb"].to_numpy()
            whatif[idx], days[idx] = structural_what_if(structural, sub, task, base=base)
        cost = cfg.action_cost(task)
        ok, gain = task_qualifies(mode, applicable_=app, whatif=whatif, point=point, lcb=lcb, cost=cost,
                                  value=value, min_uplift=min_lcb)
        qualifies[:, k] = ok
        net[:, k] = np.where(ok, value * gain - cost, -np.inf)
        cols[f"{task}_applicable"] = app
        cols[f"{task}_effect_point"] = np.round(point, 4)
        cols[f"{task}_effect_lcb"] = np.round(lcb, 4)
        cols[f"{task}_whatif_uplift"] = np.round(whatif, 4)
        cols[f"{task}_structural_days_saved"] = np.round(days, 1)
        cols[f"{task}_qualifies"] = ok
    any_task = qualifies.any(axis=1)
    order = np.argsort(-net, axis=1)
    tasks = [";".join(TASKS[j] for j in order[i] if qualifies[i, j]) for i in range(n)]
    vids = state["vehicle_id"].astype(str).to_numpy()
    draw = np.array([holdout_draw(v, cycle_id, salt) for v in vids])
    holdout = any_task & (draw < share)
    pp = state["price_position"].to_numpy(float)
    conds = [~at_risk, any_task & holdout, any_task, ~stalled, pp > price_thr]
    decision = np.select(conds, ["MONITOR", "HOLDOUT_NO_ACTION", "QUEUE_FIX", "MONITOR", "REVIEW_PRICE"], "REVIEW_OTHER")
    reason = np.select(
        conds,
        ["NOT_AT_RISK", "RANDOMIZED_HOLDOUT", "TASK_CLEARS_EVIDENCE_AND_ROI_GATES", "WATCH_NO_QUALIFYING_TASK",
         "PRICE_ABOVE_MARKET_NO_RELIABLE_TASK"],
        "NO_TASK_WITH_RELIABLE_EFFECT")
    best = order[:, 0]
    best_whatif = np.array([cols[f"{TASKS[b]}_whatif_uplift"][i] for i, b in enumerate(best)])
    best_point = np.array([cols[f"{TASKS[b]}_effect_point"][i] for i, b in enumerate(best)])
    disagree = any_task & (best_point < 0.5 * best_whatif)          # causal estimate well below the what-if
    out = pd.DataFrame({"vehicle_id": vids, "decision": decision, "reason": reason,
                        "tasks": np.where(decision == "QUEUE_FIX", tasks, ""),
                        "model_disagrees": disagree, "holdout_draw": np.round(draw, 6)})
    for c, val in cols.items():
        out[c] = val
    out["expected_value_usd"] = np.where(any_task, np.round(np.max(np.where(np.isfinite(net), net, -1e9), axis=1), 0), 0.0)
    return out


def apply_capacity(out: pd.DataFrame, dealer_id: np.ndarray, max_share: float | None) -> pd.DataFrame:
    """Rank tasked units within each dealer by expected value and, if ``max_share`` is set,
    keep at most that share of the dealer's scored units on the task list.

    Units beyond capacity become MONITOR (reason TASK_QUALIFIES_BEYOND_DEALER_CAPACITY) and keep
    their task evidence columns, so they can be pulled in when capacity frees up. The holdout
    draw is a hash independent of rank, so it stays randomized within capacity.
    """
    out = out.copy()
    tasked = out["decision"].isin(["QUEUE_FIX", "HOLDOUT_NO_ACTION"]).to_numpy()
    out["priority_rank"] = pd.array([pd.NA] * len(out), dtype="Int64")
    if not tasked.any():
        return out
    frame = pd.DataFrame({"dealer": np.asarray(dealer_id), "value": out["expected_value_usd"].to_numpy(float),
                          "tasked": tasked})
    rank = frame[tasked].groupby("dealer")["value"].rank(method="first", ascending=False).astype(int)
    out.loc[rank.index, "priority_rank"] = rank.to_numpy()
    if max_share is not None:
        n_dealer = frame.groupby("dealer")["dealer"].transform("size")
        cap = np.maximum(np.floor(max_share * n_dealer), 1).astype(int)
        over = tasked & (out["priority_rank"].fillna(0).to_numpy(int) > cap.to_numpy())
        out.loc[over, "decision"] = "MONITOR"
        out.loc[over, "reason"] = "TASK_QUALIFIES_BEYOND_DEALER_CAPACITY"
        out.loc[over, "tasks"] = ""
    return out
