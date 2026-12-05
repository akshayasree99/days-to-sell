"""Post-hoc survival recalibration that cannot change rankings.

``SurvivalRecalibrator`` fits one increasing map ``g`` from predicted survival
probability to observed survival probability, pooled over several horizons,
with inverse-probability-of-censoring weights (units censored before a horizon
are dropped for that horizon; the rest are weighted by 1/G). Applying the same
increasing ``g`` to every unit at every horizon keeps each horizon's ranking,
so concordance is unchanged while calibration improves.

This is a simpler, auditable relative of Conformalized Survival Distributions
(Qi, Yu & Greiner, ICML 2024), which likewise post-processes predicted
distributions to fix calibration while preserving discrimination. The rule
for using it is fixed in advance: it is applied only if it lowers the
calibration error on the *next* backtest origin (``dts.detect.backtest``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dts.detect.metrics import _step_eval, censoring_survival

DEFAULT_HORIZONS = (7, 14, 21, 30, 45, 60)


@dataclass
class SurvivalRecalibrator:
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    x_: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    y_: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    fitted: bool = False

    def fit(self, surv: np.ndarray, time: np.ndarray, event: np.ndarray) -> "SurvivalRecalibrator":
        from sklearn.isotonic import IsotonicRegression

        time, event = np.asarray(time, float), np.asarray(event, bool)
        gt, gs = censoring_survival(time, event)
        xs, ys, ws = [], [], []
        for h in self.horizons:
            if h >= surv.shape[1]:
                continue
            known = (time > h) | event
            g = np.maximum(_step_eval(gt, gs, np.minimum(time, h), left=True), 0.05)
            xs.append(surv[known, h])
            ys.append((time[known] > h).astype(float))
            ws.append(1.0 / g[known])
        x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(x, y, sample_weight=w)
        grid = np.linspace(0, 1, 201)
        self.x_, self.y_ = grid, iso.predict(grid)
        self.y_[-1] = 1.0
        self.fitted = True
        return self

    def transform(self, surv: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return surv
        out = np.interp(surv, self.x_, self.y_)
        out[:, 0] = 1.0
        return np.minimum.accumulate(out, axis=1)


@dataclass
class HazardPowerRecalibrator:
    """Two-parameter recalibration of a survival curve: H'(t) = a * H(t) ** b.

    ``H = -log S`` is the predicted cumulative hazard from today. With a, b > 0
    the map is increasing, so every horizon keeps its ranking (C is unchanged).
    Fitted by minimizing the IPCW Brier score pooled over several horizons. It
    has two degrees of freedom instead of the isotonic map's ~200, which is the
    point: drift between origins is mostly a level/shape shift, and a flexible
    map fitted on one origin overfits that origin (see ``SurvivalRecalibrator``).
    """

    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    a: float = 1.0
    b: float = 1.0
    fitted: bool = False

    @staticmethod
    def _apply(surv: np.ndarray, a: float, b: float) -> np.ndarray:
        h = -np.log(np.clip(surv, 1e-12, 1.0))
        return np.exp(-a * h ** b)

    def fit(self, surv: np.ndarray, time: np.ndarray, event: np.ndarray) -> "HazardPowerRecalibrator":
        from scipy.optimize import minimize

        time, event = np.asarray(time, float), np.asarray(event, bool)
        gt, gs = censoring_survival(time, event)
        cols, ys, ws, rows = [], [], [], []
        for h in self.horizons:
            if h >= surv.shape[1]:
                continue
            known = (time > h) | event
            g = np.maximum(_step_eval(gt, gs, np.minimum(time, h), left=True), 0.05)
            rows.append(surv[known, h])
            ys.append((time[known] > h).astype(float))
            ws.append(1.0 / g[known])
        x, y, w = np.concatenate(rows), np.concatenate(ys), np.concatenate(ws)

        def loss(theta):
            p = self._apply(x[None, :], np.exp(theta[0]), np.exp(theta[1]))[0]
            return float(np.sum(w * (p - y) ** 2) / np.sum(w))

        res = minimize(loss, x0=np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
        self.a, self.b = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
        self.fitted = True
        return self

    def transform(self, surv: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return surv
        out = self._apply(surv, self.a, self.b)
        out[:, 0] = 1.0
        return out

    def transform_cumhaz(self, cumhaz: np.ndarray) -> np.ndarray:
        """Same map on a cumulative hazard matrix (used for the competing-risk retail hazard)."""
        return self.a * np.maximum(cumhaz, 0.0) ** self.b if self.fitted else cumhaz
