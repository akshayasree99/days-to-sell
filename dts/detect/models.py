"""Survival models behind one interface: ``survival(state, horizon, from_age)``.

``survival`` returns an ``(n, horizon + 1)`` matrix whose column ``d`` is the
probability that the unit is still not retail-sold ``d`` days after the
start point: today (``from_age=True``, conditional on being on the lot at its
current age) or its list date (``from_age=False``).

Production model
    ``PEMGradientBoosting``: piecewise-exponential hazard with gradient-boosted
    trees (LightGBM, MIT). Each 7-day interval on lot is a Poisson row with the
    listing state at the interval start, so price drops, re-shoots and spec
    fixes enter as time-varying covariates; trees learn the baseline hazard,
    nonlinearity and interactions. Method: Bender, Rügamer, Scheipl & Bischl,
    "A General Machine Learning Framework for Survival Analysis" (ECML 2020);
    the same reduction underlies pycox's PC-Hazard and soda-inria/hazardous.

Challengers (benchmarked, not shipped unless they win the backtest)
    ``PEMPoissonGLM``    same layout, linear (sklearn PoissonRegressor)
    ``StaticCox``        lifelines CoxPH on one snapshot row per car (the v1 design)
    ``StaticWeibullAFT`` lifelines Weibull AFT on the same snapshot rows
    ``StaticXGBAFT``     XGBoost survival:aft on the same snapshot rows
    ``StaticRSF``        scikit-survival RSF (GPL-3.0: benchmark only, never shipped)
    ``MarginalKM``       Kaplan-Meier, no covariates
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dts.features import (CATEGORICAL, COMPETING_FEATURES, FEATURES, LANDMARK_FEATURES, MODEL_FEATURES,
                          TIME_FEATURE, future_grid, landmark_rows)

DYNAMIC_ONLY = ("price_change_pct", "n_price_drops", "days_since_price_change")
STATIC_FEATURES = tuple(f for f in FEATURES if f not in DYNAMIC_ONLY)


def _categorize(df: pd.DataFrame, categories: dict[str, list[str]], cols) -> pd.DataFrame:
    x = df[list(cols)].copy()
    for c in CATEGORICAL:
        if c in x:
            x[c] = pd.Categorical(x[c].astype(str), categories=categories[c])
    return x


class _OneHot:
    """Deterministic one-hot + standardization for linear models."""

    def fit(self, df: pd.DataFrame, cols, categories):
        self.cols, self.categories = list(cols), categories
        x = self._raw(df)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        return self

    def _raw(self, df):
        parts = []
        for c in self.cols:
            if c in CATEGORICAL:
                cats = self.categories[c][1:]
                vals = df[c].astype(str).to_numpy()
                parts.append(np.stack([(vals == k).astype(float) for k in cats], 1))
            else:
                parts.append(df[c].to_numpy(float)[:, None])
        return np.hstack(parts)

    def transform(self, df):
        return (self._raw(df) - self.mean) / self.std


def _curves_from_rates(rate: np.ndarray, rep: np.ndarray, exposure: np.ndarray, n: int, horizon: int) -> np.ndarray:
    daily = np.repeat(rate, exposure.astype(int)).reshape(n, horizon)
    cum = np.cumsum(daily, axis=1)
    out = np.ones((n, horizon + 1))
    out[:, 1:] = np.exp(-cum)
    return out


class PEMModel:
    interval_days = 7
    name = "pem"
    person_period = True          # fitted on person-period rows; static models take one snapshot row per car

    def survival(self, state: pd.DataFrame, horizon: int, from_age: bool = True, overrides=None) -> np.ndarray:
        rows, rep, exposure = future_grid(state, interval_days=self.interval_days, horizon_days=horizon,
                                          from_age=from_age, overrides=overrides)
        return _curves_from_rates(self.rate(rows), rep, exposure, len(state), horizon)


class PEMGradientBoosting(PEMModel):
    name = "pem_gbm"

    def __init__(self, params: dict | None = None, seed: int = 0, interval_days: int = 7,
                 features: tuple[str, ...] = MODEL_FEATURES, event_col: str = "event"):
        self.params = dict(params or {})
        self.seed = seed
        self.interval_days = interval_days
        self.features = tuple(features)
        self.event_col = event_col

    def fit(self, pp: pd.DataFrame, categories: dict) -> "PEMGradientBoosting":
        import lightgbm as lgb

        self.categories = categories
        x = _categorize(pp, categories, self.features)
        y = pp[self.event_col].to_numpy(float) / pp["exposure"].to_numpy(float)
        params = dict(self.params)
        signs = params.pop("monotone", None)
        if signs:
            # Domain knowledge as constraints: e.g. better photos or a lower price can
            # never lower the sale hazard. Removes wrong-sign what-ifs (dts.fix.policy).
            params["monotone_constraints"] = [int(signs.get(f, 0)) for f in self.features]
            params.setdefault("monotone_constraints_method", "advanced")
        self.model = lgb.LGBMRegressor(objective="poisson", random_state=self.seed, verbose=-1, **params)
        self.model.fit(x, y, sample_weight=pp["exposure"].to_numpy(float))
        return self

    def rate(self, rows: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(_categorize(rows, self.categories, self.features)), 1e-7, 5.0)


class LandmarkPEMGradientBoosting(PEMGradientBoosting):
    """Detect risk model: landmark piecewise-exponential GBM with engagement.

    Trained on landmark rows (``dts.features.landmark_rows``), so its forecast
    already includes what dealers usually do next. Used for stall risk; not
    for what-if questions (that is the structural ``PEMGradientBoosting``).
    """

    name = "landmark_pem_gbm"

    def __init__(self, params: dict | None = None, seed: int = 0, interval_days: int = 7,
                 horizon_days: int = 63, features: tuple[str, ...] = LANDMARK_FEATURES, event_col: str = "event"):
        super().__init__(params, seed, interval_days, features, event_col)
        self.horizon_days = horizon_days

    def fit(self, pp: pd.DataFrame, categories: dict) -> "LandmarkPEMGradientBoosting":
        lm = landmark_rows(pp, horizon_days=self.horizon_days, interval_days=self.interval_days)
        return super().fit(lm, categories)

    def survival(self, state: pd.DataFrame, horizon: int, from_age: bool = True, overrides=None) -> np.ndarray:
        if not from_age:
            raise ValueError("The landmark risk model forecasts from today's age only.")
        rows, rep, exposure = future_grid(state, interval_days=self.interval_days, horizon_days=horizon,
                                          from_age=True, overrides=overrides, landmark=True)
        return _curves_from_rates(self.rate(rows), rep, exposure, len(state), horizon)


class CompetingRiskLandmarkGBM(PEMModel):
    """Detect risk model with wholesale as a competing exit (cause-specific hazards).

    Two landmark PEM-GBMs share one set of landmark rows: one for the retail-sale
    hazard and one for the wholesale hazard. Both see ``days_to_aged_limit``
    (the dealer's aged-unit policy, known in advance). ``survival`` is the
    retail curve with wholesale treated as censoring (comparable with every
    other model in the backtest); ``cif_retail`` is the cumulative incidence
    of a retail sale *given that the car may be wholesaled first*, which is what
    "P(no retail sale in 30 days)" and "P(retail sale before the aged limit)"
    mean to a dealer (Putter, Fiocco & Geskus, Stat. Med. 2007; the PEM
    reduction handles cause-specific hazards directly, Bender et al. 2020).
    """

    name = "landmark_cr_gbm"

    def __init__(self, params: dict | None = None, seed: int = 0, interval_days: int = 7, horizon_days: int = 63):
        self.interval_days = interval_days
        self.horizon_days = horizon_days
        self.retail = LandmarkPEMGradientBoosting(params, seed, interval_days, horizon_days, COMPETING_FEATURES)
        self.wholesale = LandmarkPEMGradientBoosting(params, seed + 1, interval_days, horizon_days, COMPETING_FEATURES,
                                                     event_col="event_wholesale")

    def fit(self, pp: pd.DataFrame, categories: dict) -> "CompetingRiskLandmarkGBM":
        lm = landmark_rows(pp, horizon_days=self.horizon_days, interval_days=self.interval_days)
        PEMGradientBoosting.fit(self.retail, lm, categories)
        PEMGradientBoosting.fit(self.wholesale, lm, categories)
        self.categories = categories
        return self

    def _daily(self, state: pd.DataFrame, horizon: int, overrides=None):
        if "aged_limit_days" not in state.columns:
            raise ValueError("The competing-risk model needs aged_limit_days for every unit.")
        rows, rep, exposure = future_grid(state, interval_days=self.interval_days, horizon_days=horizon,
                                          from_age=True, overrides=overrides, landmark=True)
        n = len(state)
        r = np.repeat(self.retail.rate(rows), exposure.astype(int)).reshape(n, horizon)
        w = np.repeat(self.wholesale.rate(rows), exposure.astype(int)).reshape(n, horizon)
        return r, w

    def survival(self, state: pd.DataFrame, horizon: int, from_age: bool = True, overrides=None) -> np.ndarray:
        if not from_age:
            raise ValueError("The landmark risk model forecasts from today's age only.")
        r, _ = self._daily(state, horizon, overrides)
        out = np.ones((len(state), horizon + 1))
        out[:, 1:] = np.exp(-np.cumsum(r, axis=1))
        return out

    def curves(self, state: pd.DataFrame, horizon: int, overrides=None) -> dict[str, np.ndarray]:
        """Net retail survival, all-cause survival and the retail / wholesale cumulative incidences."""
        r, w = self._daily(state, horizon, overrides)
        n = len(state)
        tot = r + w
        s_all = np.ones((n, horizon + 1))
        s_all[:, 1:] = np.exp(-np.cumsum(tot, axis=1))
        p_exit = s_all[:, :-1] * (1.0 - np.exp(-tot))
        share = np.divide(r, tot, out=np.zeros_like(r), where=tot > 0)
        cif_r = np.zeros((n, horizon + 1))
        cif_r[:, 1:] = np.cumsum(p_exit * share, axis=1)
        cif_w = np.zeros((n, horizon + 1))
        cif_w[:, 1:] = np.cumsum(p_exit * (1.0 - share), axis=1)
        net = np.ones((n, horizon + 1))
        net[:, 1:] = np.exp(-np.cumsum(r, axis=1))
        return {"net_retail_survival": net, "all_cause_survival": s_all, "cif_retail": cif_r, "cif_wholesale": cif_w}


class PEMPoissonGLM(PEMModel):
    name = "pem_glm"

    def __init__(self, interval_days: int = 7, max_week: int = 26):
        self.interval_days = interval_days
        self.max_week = max_week

    def _x(self, df):
        x = self.enc.transform(df)
        wk = np.minimum(df[TIME_FEATURE].to_numpy(int), self.max_week)
        return np.hstack([x, (wk[:, None] == np.arange(1, self.max_week + 1)).astype(float)])

    def fit(self, pp: pd.DataFrame, categories: dict) -> "PEMPoissonGLM":
        from sklearn.linear_model import PoissonRegressor

        self.enc = _OneHot().fit(pp, FEATURES, categories)
        y = pp["event"].to_numpy(float) / pp["exposure"].to_numpy(float)
        self.model = PoissonRegressor(alpha=1e-4, max_iter=1000)
        self.model.fit(self._x(pp), y, sample_weight=pp["exposure"].to_numpy(float))
        return self

    def rate(self, rows):
        return np.clip(self.model.predict(self._x(rows)), 1e-7, 5.0)


class StaticModel:
    """Fits on one row per car with its *latest* listing state and total duration,
    which is how a single DMS inventory snapshot is usually modelled (v1)."""

    name = "static"

    def survival(self, state: pd.DataFrame, horizon: int, from_age: bool = True, overrides=None) -> np.ndarray:
        st = state.reset_index(drop=True)
        if overrides:
            st = st.copy()
            for c, val in overrides.items():
                st[c] = val
        age = st["age_days"].to_numpy(int) if from_age else np.zeros(len(st), int)
        max_t = int(age.max()) + horizon if len(st) else horizon
        full = self.unconditional(st, np.arange(max_t + 1))
        r = np.arange(len(st))[:, None]
        cols = age[:, None] + np.arange(horizon + 1)[None, :]
        num = full[r, cols]
        den = np.maximum(full[np.arange(len(st)), age][:, None], 1e-9)
        return np.clip(num / den, 0.0, 1.0)


class StaticCox(StaticModel):
    name = "static_cox"

    def fit(self, snap: pd.DataFrame, categories: dict):
        from lifelines import CoxPHFitter

        self.enc = _OneHot().fit(snap, STATIC_FEATURES, categories)
        x = pd.DataFrame(self.enc.transform(snap))
        x.columns = [f"x{i}" for i in range(x.shape[1])]
        x["T"], x["E"] = snap["duration_days"].to_numpy(float), snap["retail_sold"].to_numpy(int)
        self.model = CoxPHFitter(penalizer=0.01).fit(x, "T", "E")
        return self

    def unconditional(self, st, times):
        x = pd.DataFrame(self.enc.transform(st), columns=[f"x{i}" for i in range(len(self.enc.mean))])
        return self.model.predict_survival_function(x, times=times).to_numpy().T


class StaticWeibullAFT(StaticCox):
    name = "static_weibull_aft"

    def fit(self, snap, categories):
        from lifelines import WeibullAFTFitter

        self.enc = _OneHot().fit(snap, STATIC_FEATURES, categories)
        x = pd.DataFrame(self.enc.transform(snap))
        x.columns = [f"x{i}" for i in range(x.shape[1])]
        x["T"], x["E"] = np.maximum(snap["duration_days"].to_numpy(float), 0.5), snap["retail_sold"].to_numpy(int)
        self.model = WeibullAFTFitter(penalizer=0.01).fit(x, "T", "E")
        return self


class StaticXGBAFT(StaticModel):
    name = "static_xgb_aft"
    sigma = 1.0

    def fit(self, snap, categories):
        import xgboost as xgb

        self.enc = _OneHot().fit(snap, STATIC_FEATURES, categories)
        t = np.maximum(snap["duration_days"].to_numpy(float), 0.5)
        ev = snap["retail_sold"].to_numpy(bool)
        d = xgb.DMatrix(self.enc.transform(snap))
        d.set_float_info("label_lower_bound", t)
        d.set_float_info("label_upper_bound", np.where(ev, t, np.inf))
        self.model = xgb.train({"objective": "survival:aft", "aft_loss_distribution": "normal",
                                "aft_loss_distribution_scale": self.sigma, "eta": 0.05, "max_depth": 4,
                                "min_child_weight": 20, "subsample": 0.8, "verbosity": 0}, d, 400)
        return self

    def unconditional(self, st, times):
        import xgboost as xgb
        from scipy.stats import norm

        mu = np.log(np.maximum(self.model.predict(xgb.DMatrix(self.enc.transform(st))), 1e-3))
        lt = np.log(np.maximum(times, 1e-3))[None, :]
        out = norm.sf((lt - mu[:, None]) / self.sigma)
        out[:, 0] = 1.0
        return out


class StaticRSF(StaticModel):
    """scikit-survival RSF. GPL-3.0-or-later: benchmark only; never in a bundle."""

    name = "static_rsf_benchmark_only"

    def fit(self, snap, categories):
        from sksurv.ensemble import RandomSurvivalForest

        self.enc = _OneHot().fit(snap, STATIC_FEATURES, categories)
        y = np.array(list(zip(snap["retail_sold"].astype(bool), np.maximum(snap["duration_days"], 0.5))),
                     dtype=[("e", bool), ("t", float)])
        self.model = RandomSurvivalForest(n_estimators=200, min_samples_leaf=25, max_features="sqrt",
                                          n_jobs=-1, random_state=0).fit(self.enc.transform(snap), y)
        return self

    def unconditional(self, st, times):
        fns = self.model.predict_survival_function(self.enc.transform(st))
        t_max = self.model.unique_times_[-1]
        return np.stack([np.r_[1.0, f(np.minimum(times[1:], t_max))] for f in fns])


class MarginalKM(StaticModel):
    name = "marginal_km"

    def fit(self, snap, categories):
        from dts.detect.metrics import km_curve

        self.ut, self.s = km_curve(snap["duration_days"].to_numpy(float), snap["retail_sold"].to_numpy(bool))
        return self

    def unconditional(self, st, times):
        from dts.detect.metrics import _step_eval

        row = _step_eval(self.ut, self.s, times)
        return np.tile(np.maximum(row, 1e-6), (len(st), 1))


def snapshot_rows(tables: dict, summary: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    """One row per training car with its last listing state before exit/cutoff (v1 layout)."""
    last = pp.sort_values(["vehicle_id", TIME_FEATURE]).groupby("vehicle_id").tail(1)
    snap = last.drop(columns=["event", "exposure"]).merge(summary[["vehicle_id", "duration_days", "retail_sold"]],
                                                          on="vehicle_id")
    return snap.reset_index(drop=True)


ALL_MODELS = {
    "landmark_cr_gbm": CompetingRiskLandmarkGBM,
    "landmark_pem_gbm": LandmarkPEMGradientBoosting,
    "pem_gbm": PEMGradientBoosting,
    "pem_glm": PEMPoissonGLM,
    "static_cox": StaticCox,
    "static_weibull_aft": StaticWeibullAFT,
    "static_xgb_aft": StaticXGBAFT,
    "static_rsf_benchmark_only": StaticRSF,
    "marginal_km": MarginalKM,
}
SHIPPABLE = ("landmark_cr_gbm", "landmark_pem_gbm", "pem_gbm", "pem_glm", "static_cox", "static_weibull_aft", "static_xgb_aft")
