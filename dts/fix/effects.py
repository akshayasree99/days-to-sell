"""Causal effect of each dealer task, estimated from the dealer's own history.

v1 predicted "days saved" by editing a feature and re-running a predictive
model. That answers "what does the model say", not "what happens if we do
it": dealers re-shoot photos *because* a car is slow, so in the data
re-shot cars sell slower, and a predictive model learns that. v1's
post-hoc check found 26-35% of queued fixes gave false comfort.

v2 estimates the effect of a task directly, with standard tools for
observational causal inference:

1. **Target-trial emulation** (Hernán & Robins, Am. J. Epidemiol. 2016)
   with sequential daily trials and treatment fixed at time zero (Hernán et
   al., J. Clin. Epidemiol. 2016 on immortal time). Every day a car is on the
   lot is a trial. Eligible: on the lot at the decision day and the task still
   applicable. Treated: the task was carried out that day. Baseline
   covariates: the listing state, price position, market and dealer context
   and the *lead flow observed so far*, which is what drives dealers to act.
   Outcome: a retail sale in the 30 days after the decision day (wholesale
   counts as no sale). Untreated person-days are sampled at a known rate and
   inverse-weighted. (v2.1 used "task within the next 7 days", which carries
   immortal-time bias once tasks are done after the decision day.)
2. **Cross-fitted AIPW** (doubly robust; Robins et al. 1994; Chernozhukov et
   al. 2018) with gradient-boosted propensity and outcome models, folds
   grouped by vehicle, propensities trimmed to [0.02, 0.98], standard
   errors clustered by vehicle.
3. **DR-learner CATE** (Kennedy 2023): regress the AIPW pseudo-outcomes on
   covariates to get a per-car effect estimate.
4. **GATES and BLP** (Chernozhukov, Demirer, Duflo & Fernández-Val,
   Econometrica 2025): sort cars into quartiles of the out-of-fold CATE,
   estimate each quartile's average effect with an honest confidence
   interval, and test whether the heterogeneity is real. The Fix policy
   gates on the quartile's *lower confidence bound*, not the point estimate.
5. **Refutation**: a permutation placebo (treatment shuffled within
   dealer x week, expected effect 0) and an E-value (VanderWeele & Ding
   2017) for the strength of unmeasured confounding needed to explain away
   the average effect.

EconML (MIT) and DoWhy (MIT) implement the same estimators; they were
evaluated and not adopted to keep the serving image small and auditable.
``tests/v2/test_v2_effects_and_policy.py`` checks this implementation recovers a planted
effect under confounding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dts.features import (CATEGORICAL, ENGAGEMENT, FEATURES, AsOfContext, _effective, _engagement_asof,
                          _exits, _finish, _listed_frame, _state_asof, _supply_asof, LISTING_STATE)
from dts.fix.actions import EVENT_OF

TRIAL_FEATURES: tuple[str, ...] = (*FEATURES, *ENGAGEMENT, "age_days")
Z90 = 1.2815515655446004


def build_trials(tables: dict, ctx: AsOfContext, action: str, *, max_week: int = 10,
                 window_days: int = 30, lookback_days: int = 540, design: str = "daily",
                 control_sample_rate: float = 0.08, seed: int = 0) -> pd.DataFrame:
    """Sequential trials for one task, using only data before ``ctx.as_of``.

    ``design="daily"`` (default, v2.2): one trial per car per day on the lot
    (ages 1 .. 7 x ``max_week``). Treated = the task was carried out *on the
    decision day*; outcome = retail sale in the next ``window_days``. Treatment
    is fixed at time zero (grace period 0), so a car that sells before a task
    would have happened is never moved out of the treated arm: no immortal
    time. The contrast is "do it today" vs "usual care from today" (which may
    include doing it later): exactly the queue-now-or-not decision the policy
    makes. All treated person-days are kept; untreated person-days are sampled
    with probability ``control_sample_rate`` (deterministic hash) and carry
    weight 1/rate, so every estimate is for the full population of trials.

    ``design="weekly_window"`` (v2.1, kept for the bias comparison only):
    weekly trials, treated = task in the next 7 days. When tasks are carried
    out after the decision day, a car that sells first can only be untreated,
    which biases the effect upwards (immortal time).
    """
    if design not in ("daily", "weekly_window"):
        raise ValueError(design)
    as_of = ctx.as_of
    events = tables["listing_events"]
    events = events[events["event_date"] < as_of]
    v = _listed_frame(tables, as_of, lookback_days)
    exits = _exits(events).reindex(v["vehicle_id"])
    exit_date = exits["event_date"].to_numpy()
    retail = (exits["event_type"] == "SOLD_RETAIL").to_numpy()
    ev_name = EVENT_OF[action]
    acts = events[events["event_type"] == ev_name][["vehicle_id", "event_date"]]
    ages = range(1, 7 * max_week + 1) if design == "daily" else [7 * w - 1 for w in range(1, max_week + 1)]
    act_keys = set(zip(acts["vehicle_id"], acts["event_date"])) if design == "daily" else set()
    frames = []
    for a in ages:
        b = v["list_date"] + pd.Timedelta(days=a)
        alive = ~(pd.Series(exit_date) <= b.to_numpy()).to_numpy()
        follow = ((b + pd.Timedelta(days=window_days)) < as_of).to_numpy()
        m = alive & follow
        if not m.any():
            continue
        f = v[m].copy()
        f["decision_date"] = b[m].to_numpy()
        f["week"] = a // 7 + 1
        f["_exit_date"] = exit_date[m]
        f["_retail"] = retail[m]
        if design == "daily":
            hit = np.fromiter(((vid, d) in act_keys for vid, d in zip(f["vehicle_id"], f["decision_date"])),
                              bool, len(f))
            u = _uniform_hash(f["vehicle_id"], f["decision_date"], seed)
            f = f[hit | (u < control_sample_rate)]
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    st = _state_asof(_effective(events), pd.DataFrame({"vehicle_id": t["vehicle_id"], "at": t["decision_date"]}))
    for c in (*LISTING_STATE, "n_price_drops", "last_price_change_date"):
        t[c] = st[c].to_numpy()
    t["at"] = t["decision_date"]
    t["age_days"] = (t["decision_date"] - t["list_date"]).dt.days
    nxt = t["decision_date"] + pd.Timedelta(days=1)
    t["market_days_supply"] = _supply_asof(tables["market_supply"], t["region"], t["segment"], nxt)
    eng = tables["engagement_weekly"]
    eng = eng[eng["week_end_date"] < as_of]
    t["leads_last_week"], t["leads_mean_to_date"] = _engagement_asof(eng, t["vehicle_id"], nxt)
    t["dealer_rate_log_ratio"] = ctx.dealer.transform(t["dealer_id"])
    t = _finish(t, ctx.fair_value.predict(t), t["initial_price_ask"].to_numpy(float))
    # eligibility: the task must still be possible at the decision day
    prior = acts.merge(t[["vehicle_id", "decision_date"]].drop_duplicates(), on="vehicle_id")
    done_before = prior[prior["event_date"] < prior["decision_date"]][["vehicle_id", "decision_date"]].drop_duplicates()
    done_before["_done"] = True
    t = t.merge(done_before, on=["vehicle_id", "decision_date"], how="left")
    t["_done"] = t["_done"].fillna(False).astype(bool)
    if action == "COMPLETE_SPECS":
        elig = t["missing_specs_count"] > 0
    elif action == "ADD_INSPECTION_REPORT":
        elig = t["has_inspection_report"] < 0.5
    elif action == "RESHOOT_PHOTOS":
        elig = ~t["_done"]
    else:
        elig = pd.Series(True, index=t.index)
    t = t[elig.to_numpy()].reset_index(drop=True)
    within = acts.merge(t[["vehicle_id", "decision_date"]], on="vehicle_id")
    grace = 1 if design == "daily" else 7
    within = within[(within["event_date"] >= within["decision_date"])
                    & (within["event_date"] < within["decision_date"] + pd.Timedelta(days=grace))]
    treated = within[["vehicle_id", "decision_date"]].drop_duplicates()
    treated["treated"] = 1
    t = t.merge(treated, on=["vehicle_id", "decision_date"], how="left")
    t["treated"] = t["treated"].fillna(0).astype(int)
    t["weight"] = np.where(t["treated"] == 1, 1.0, 1.0 / control_sample_rate) if design == "daily" else 1.0
    end = t["decision_date"] + pd.Timedelta(days=window_days)
    ex = pd.to_datetime(t["_exit_date"])
    t["outcome"] = (t["_retail"].astype(bool) & (ex > t["decision_date"]) & (ex <= end)).astype(int)
    return t.drop(columns=["_exit_date", "_retail", "_done"])


def trial_kwargs(cfg) -> dict:
    """Trial-design settings from config (shared by the build and the Fix validation)."""
    f = cfg.raw["fix"]
    return {"max_week": int(f["max_trial_week"]), "window_days": int(f["outcome_window_days"]),
            "design": str(f.get("trial_design", "daily")), "control_sample_rate": float(f.get("control_sample_rate", 0.08))}


def _uniform_hash(vehicle_id: pd.Series, day: pd.Series, seed: int) -> np.ndarray:
    """Deterministic U(0,1) per (vehicle, day): the control sample is reproducible and order-free."""
    key = vehicle_id.astype(str).to_numpy() + "|" + pd.to_datetime(day).dt.strftime("%Y-%m-%d").to_numpy() + f"|{seed}"
    h = pd.util.hash_array(key.astype(object), categorize=False)
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _x(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    x = df[list(TRIAL_FEATURES)].copy()
    for c in CATEGORICAL:
        x[c] = pd.Categorical(x[c].astype(str), categories=categories[c])
    return x


def _clf(seed: int):
    import lightgbm as lgb

    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)


def _reg(seed: int):
    import lightgbm as lgb

    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=300,
                             subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1)


def _w(t: pd.DataFrame) -> np.ndarray:
    return t["weight"].to_numpy(float) if "weight" in t else np.ones(len(t))


def _cluster_mean_se(values: np.ndarray, clusters: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """Weighted mean and its cluster-robust (by vehicle) standard error."""
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    w = np.ones(n) if w is None else np.asarray(w, float)
    mean = float(np.sum(w * values) / w.sum())
    sums = pd.Series(w * (values - mean)).groupby(clusters).sum().to_numpy()
    return mean, float(np.sqrt((sums ** 2).sum()) / w.sum())


def _wquantile(x: np.ndarray, w: np.ndarray, qs: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    return np.interp(qs, cw, x[o])


def aipw_pseudo_outcomes(t: pd.DataFrame, categories: dict, *, folds: int = 5, seed: int = 0,
                         clip: float = 0.02) -> pd.DataFrame:
    """Cross-fitted propensity, outcome models and AIPW pseudo-outcomes (folds by vehicle).

    The propensity model is fitted with the trial weights, so with sampled
    controls it estimates the *population* probability of treatment. Outcome
    models are fitted within each arm, where the sampling (which depends only
    on treatment) does not change the conditional outcome distribution.
    """
    rng = np.random.default_rng(seed)
    vids = t["vehicle_id"].unique()
    fold_of = pd.Series(rng.integers(0, folds, len(vids)), index=vids)
    fold = t["vehicle_id"].map(fold_of).to_numpy()
    x = _x(t, categories)
    a = t["treated"].to_numpy()
    y = t["outcome"].to_numpy(float)
    wt = _w(t)
    e, mu1, mu0 = np.empty(len(t)), np.empty(len(t)), np.empty(len(t))
    for k in range(folds):
        tr, te = fold != k, fold == k
        e[te] = _clf(seed).fit(x[tr], a[tr], sample_weight=wt[tr]).predict_proba(x[te])[:, 1]
        m1 = tr & (a == 1)
        m0 = tr & (a == 0)
        mu1[te] = _clf(seed).fit(x[m1], y[m1]).predict_proba(x[te])[:, 1]
        mu0[te] = _clf(seed).fit(x[m0], y[m0]).predict_proba(x[te])[:, 1]
    out = pd.DataFrame({"fold": fold, "e": e, "mu1": mu1, "mu0": mu0, "weight": wt})
    # Overlap is judged on the sample scale (all treated kept, controls at rate q): with
    # daily trials the population chance of a task on a given day is small by design, so a
    # population-scale cut-off of 0.02 would discard most legitimate trials. q = 1 -> usual rule.
    q = 1.0 / float(wt[a == 0].max()) if (a == 0).any() else 1.0
    e_s = e / (e + (1 - e) * q)
    out["overlap"] = (e_s >= clip) & (e_s <= 1 - clip)
    lo = clip * q / (1 - clip + clip * q)             # population propensity at e_s = clip
    hi = (1 - clip) * q / (clip + (1 - clip) * q)
    ec = np.clip(e, lo, hi)
    out["gamma"] = mu1 - mu0 + a * (y - mu1) / ec - (1 - a) * (y - mu0) / (1 - ec)
    return out


@dataclass
class ActionEffectModel:
    action: str
    categories: dict
    cate_model: object = None
    cutpoints: list[float] = field(default_factory=list)
    gates: list[dict] = field(default_factory=list)
    ate: dict = field(default_factory=dict)
    blp: dict = field(default_factory=dict)
    placebo: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def cate(self, state: pd.DataFrame) -> np.ndarray:
        return self.cate_model.predict(_x(state, self.categories))

    def score(self, state: pd.DataFrame) -> pd.DataFrame:
        """Per-unit point effect plus the honest group (quartile) estimate and its lower bound."""
        tau = self.cate(state)
        g = np.searchsorted(np.asarray(self.cutpoints), tau, side="right")
        tab = pd.DataFrame(self.gates)
        return pd.DataFrame({"effect_point": tau, "effect_group": g + 1,
                             "effect_group_mean": tab["effect"].to_numpy()[g],
                             "effect_lcb": tab["lcb"].to_numpy()[g]})


def fit_effect_model(t: pd.DataFrame, categories: dict, action: str, *, seed: int = 0, folds: int = 5,
                     groups: int = 4, placebo_reps: int = 1) -> ActionEffectModel:
    if t.empty or t["treated"].sum() < 50:
        raise ValueError(f"{action}: fewer than 50 treated trials; cannot estimate an effect")
    po = aipw_pseudo_outcomes(t, categories, folds=folds, seed=seed)
    keep = po["overlap"].to_numpy()
    tk, pk = t[keep].reset_index(drop=True), po[keep].reset_index(drop=True)
    gamma, clusters = pk["gamma"].to_numpy(), tk["vehicle_id"].to_numpy()
    wk = pk["weight"].to_numpy(float)
    x = _x(tk, categories)
    tau_oof = np.empty(len(tk))
    for k in range(folds):
        tr, te = pk["fold"].to_numpy() != k, pk["fold"].to_numpy() == k
        tau_oof[te] = _reg(seed).fit(x[tr], gamma[tr], sample_weight=wk[tr]).predict(x[te])
    ate, ate_se = _cluster_mean_se(gamma, clusters, wk)
    q = _wquantile(tau_oof, wk, np.linspace(0, 1, groups + 1)[1:-1])
    gidx = np.searchsorted(q, tau_oof, side="right")
    gates = []
    for g in range(groups):
        m = gidx == g
        mean, se = _cluster_mean_se(gamma[m], clusters[m], wk[m])
        gates.append({"group": g + 1, "n": int(m.sum()),
                      "mean_predicted": round(float(np.average(tau_oof[m], weights=wk[m])), 4),
                      "effect": round(mean, 4), "se": round(se, 4), "lcb": round(mean - Z90 * se, 4)})
    # Best linear predictor: gamma ~ b1 + b2 (tau - mean tau); b2 > 0 means heterogeneity is real.
    d = tau_oof - np.average(tau_oof, weights=wk)
    X = np.column_stack([np.ones_like(d), d])
    sw = np.sqrt(wk)
    beta = np.linalg.lstsq(X * sw[:, None], gamma * sw, rcond=None)[0]
    resid = gamma - X @ beta
    bread = np.linalg.inv(X.T @ (X * wk[:, None]))
    meat = sum(np.outer(s, s) for s in pd.DataFrame(X * (wk * resid)[:, None]).groupby(clusters).sum().to_numpy())
    cov = bread @ meat @ bread
    blp = {"b1_ate": round(float(beta[0]), 4), "b2_heterogeneity": round(float(beta[1]), 4),
           "b2_se": round(float(np.sqrt(cov[1, 1])), 4),
           "b2_z": round(float(beta[1] / np.sqrt(cov[1, 1])), 2) if cov[1, 1] > 0 else float("nan")}
    # Permutation placebo: shuffle treatment within dealer x week; effect should vanish.
    rng = np.random.default_rng(seed + 1)
    plac = []
    for r in range(placebo_reps):
        tp = t.copy()
        tp["treated"] = tp.groupby(["dealer_id", "week"])["treated"].transform(lambda s: rng.permutation(s.to_numpy()))
        pp = aipw_pseudo_outcomes(tp, categories, folds=folds, seed=seed + 10 + r)
        ok = pp["overlap"].to_numpy()
        plac.append(float(np.average(pp.loc[ok, "gamma"], weights=pp.loc[ok, "weight"])))
    p1 = float(np.clip(np.average(pk["mu1"], weights=wk), 1e-6, 1))
    p0 = float(np.clip(np.average(pk["mu0"], weights=wk), 1e-6, 1))
    rr = max(p1 / p0, p0 / p1)
    model = ActionEffectModel(action=action, categories=categories)
    model.cate_model = _reg(seed).fit(x, gamma, sample_weight=wk)
    model.cutpoints = [float(v) for v in q]
    model.gates = gates
    model.ate = {"effect": round(ate, 4), "se": round(ate_se, 4), "lcb90": round(ate - Z90 * ate_se, 4),
                 "e_value": round(rr + np.sqrt(rr * (rr - 1)), 3)}
    model.blp = blp
    model.placebo = {"permutation_effect_mean": round(float(np.mean(plac)), 4) if plac else float("nan"),
                     "permutation_effect_sd": round(float(np.std(plac)), 4) if plac else float("nan"),
                     "permutation_effect_max_abs": round(float(np.max(np.abs(plac))), 4) if plac else float("nan"),
                     "reps": placebo_reps}
    wt = _w(t)
    tr1 = t["treated"].to_numpy() == 1
    y = t["outcome"].to_numpy(float)
    model.diagnostics = {"n_trials": int(len(t)), "n_trials_population": int(round(wt.sum())),
                         "n_treated": int(tr1.sum()),
                         "overlap_share": round(float(np.average(keep, weights=wt)), 4),
                         "naive_difference": round(float(np.average(y[tr1], weights=wt[tr1])
                                                         - np.average(y[~tr1], weights=wt[~tr1])), 4),
                         "propensity_auc": round(_auc(t["treated"].to_numpy(), po["e"].to_numpy()), 4)}
    return model


def _auc(y, s) -> float:
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
