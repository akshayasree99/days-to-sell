"""The synthetic world's true mechanics, shared by the simulator and the oracle.

Nothing in ``dts.detect``, ``dts.explain``, ``dts.fix`` or ``dts.serve`` may
import this module: it is ground truth, used only to generate data and to
score decisions after the fact.

The retail-sale process is a proportional-hazards model on *daily* time on
lot with a Weibull baseline. Its log multiplier depends on the listing state
*at that day* (price after drops, photos after a re-shoot, ...), the calendar
(season, segment demand trend), an exogenous regional market days' supply, a
dealer demand frailty and an unobserved per-vehicle frailty. Effects are
nonlinear and heterogeneous on purpose (diminishing photo returns, segment
price elasticities, inspection reports that matter mostly for older/high
mileage cars), so a linear Cox model is not correct by construction.
"""

from __future__ import annotations

import numpy as np

WEIBULL_SHAPE = 1.35
WEIBULL_SCALE_DAYS = 60.0

MAKE_MODELS = {
    "Toyota": ("Camry", "Corolla", "RAV4"),
    "Honda": ("Civic", "Accord", "CR-V"),
    "Ford": ("Escape", "F-150", "Focus"),
    "Chevrolet": ("Malibu", "Equinox", "Silverado"),
    "Subaru": ("Impreza", "Outback", "Forester"),
    "Hyundai": ("Elantra", "Sonata", "Tucson"),
}
SEGMENT = {
    "Camry": "sedan", "Corolla": "sedan", "Civic": "sedan", "Accord": "sedan", "Focus": "sedan",
    "Malibu": "sedan", "Impreza": "sedan", "Elantra": "sedan", "Sonata": "sedan",
    "RAV4": "suv", "CR-V": "suv", "Escape": "suv", "Equinox": "suv", "Outback": "suv",
    "Forester": "suv", "Tucson": "suv",
    "F-150": "truck", "Silverado": "truck",
}
MODEL_BASE_PRICE_USD = {
    "Camry": 25_000, "Corolla": 20_000, "RAV4": 29_000, "Civic": 22_000, "Accord": 26_000,
    "CR-V": 29_000, "Escape": 20_000, "F-150": 34_000, "Focus": 16_000, "Malibu": 19_000,
    "Equinox": 23_000, "Silverado": 33_000, "Impreza": 21_000, "Outback": 28_000,
    "Forester": 26_000, "Elantra": 19_000, "Sonata": 23_000, "Tucson": 25_000,
}
MAKE_PRICE_MULTIPLIER = {"Toyota": 1.02, "Honda": 1.00, "Ford": 0.96, "Chevrolet": 0.95,
                         "Subaru": 1.01, "Hyundai": 0.94}
TRIM_MULTIPLIER = {"Base": 0.90, "Sport": 1.04, "Premium": 1.12}
REGIONS = ("Northeast", "Southeast", "Midwest", "Southwest", "West")
SEGMENTS = ("sedan", "suv", "truck")

PRICE_ELASTICITY = {"sedan": 3.4, "suv": 3.0, "truck": 2.3}
SEGMENT_BASE = {"sedan": 0.0, "suv": 0.10, "truck": 0.05}
QUALITY_STRENGTH = 0.95
ANGLE_EFFECT = 0.05
ANGLE_QUALITY_INTERACTION = 0.10
PHOTO_COUNT_EFFECT = 0.22
MISSING_SPEC_EFFECT = -0.09
INSPECTION_EFFECT_OLD = 0.32
INSPECTION_EFFECT_NEW = 0.05
WARRANTY_EFFECT = 0.10
CLUTTER_EFFECT = -0.30
VEHICLE_AGE_EFFECT = -0.003
SEASON_AMPLITUDE = 0.12
SUPPLY_ELASTICITY = 0.45
TRUCK_TREND_DROP = 0.35       # truck demand falls over the last TREND_DAYS before snapshot (drift)
SUV_TREND_RISE = 0.10
TREND_DAYS = 150
VEHICLE_FRAILTY_SD = 0.35
DEALER_FRAILTY_SD = 0.25
LEADS_BASE = 5.0
LEADS_SENSITIVITY = 0.8


def baseline_cumhaz(days: np.ndarray | float) -> np.ndarray:
    d = np.maximum(np.asarray(days, dtype=float), 0.0)
    return (d / WEIBULL_SCALE_DAYS) ** WEIBULL_SHAPE


def quality_curve(q: np.ndarray) -> np.ndarray:
    """Diminishing returns in photo quality, 0 at q=0.7, slope 1 there."""
    ref = 0.7
    return (np.log1p(4.0 * q) - np.log1p(4.0 * ref)) / (4.0 / (1.0 + 4.0 * ref))


def is_older_vehicle(age_months: np.ndarray, mileage: np.ndarray) -> np.ndarray:
    return (np.asarray(age_months) > 72) | (np.asarray(mileage) > 80_000)


def listing_log_multiplier(
    *,
    segment: np.ndarray,
    true_price_position: np.ndarray,
    photo_quality: np.ndarray,
    angle_coverage: np.ndarray,
    photo_count: np.ndarray,
    missing_specs: np.ndarray,
    has_inspection: np.ndarray,
    has_warranty: np.ndarray,
    clutter: np.ndarray,
    age_months: np.ndarray,
    mileage: np.ndarray,
) -> np.ndarray:
    """Vehicle and listing part of the true log hazard multiplier."""
    elasticity = np.array([PRICE_ELASTICITY[s] for s in segment])
    seg_base = np.array([SEGMENT_BASE[s] for s in segment])
    q = np.asarray(photo_quality, dtype=float)
    angles = np.asarray(angle_coverage, dtype=float)
    older = is_older_vehicle(age_months, mileage)
    return (
        seg_base
        - elasticity * np.asarray(true_price_position, dtype=float)
        + QUALITY_STRENGTH * quality_curve(q)
        + ANGLE_EFFECT * (angles - 5.0)
        + ANGLE_QUALITY_INTERACTION * (angles - 5.0) * (0.7 - q)
        + PHOTO_COUNT_EFFECT * (np.log1p(np.minimum(photo_count, 30)) - np.log1p(20))
        + MISSING_SPEC_EFFECT * np.asarray(missing_specs, dtype=float)
        + np.where(np.asarray(has_inspection, dtype=bool),
                   np.where(older, INSPECTION_EFFECT_OLD, INSPECTION_EFFECT_NEW), 0.0)
        + WARRANTY_EFFECT * np.asarray(has_warranty, dtype=float)
        + CLUTTER_EFFECT * (np.asarray(clutter, dtype=float) - 0.3)
        + VEHICLE_AGE_EFFECT * (np.asarray(age_months, dtype=float) - 60.0)
    )


def season_effect(day_of_year: np.ndarray) -> np.ndarray:
    return SEASON_AMPLITUDE * np.sin(2 * np.pi * (np.asarray(day_of_year, dtype=float) - 80.0) / 365.25)


def segment_trend(segment: np.ndarray, days_to_snapshot: np.ndarray) -> np.ndarray:
    """Demand trend: trucks soften and SUVs firm over the final TREND_DAYS."""
    ramp = np.clip(1.0 - np.asarray(days_to_snapshot, dtype=float) / TREND_DAYS, 0.0, 1.0)
    seg = np.asarray(segment)
    return np.where(seg == "truck", -TRUCK_TREND_DROP * ramp,
                    np.where(seg == "suv", SUV_TREND_RISE * ramp, 0.0))


def supply_effect(market_days_supply: np.ndarray) -> np.ndarray:
    return -SUPPLY_ELASTICITY * np.log(np.asarray(market_days_supply, dtype=float) / 45.0)


def fair_price(make, model, trim, age_months, mileage) -> np.ndarray:
    make_f = np.array([MAKE_PRICE_MULTIPLIER[m] for m in make], dtype=float)
    base = np.array([MODEL_BASE_PRICE_USD[m] for m in model], dtype=float)
    trim_f = np.array([TRIM_MULTIPLIER[t] for t in trim], dtype=float)
    return np.round(make_f * base * trim_f * np.exp(-0.004 * np.asarray(age_months)
                                                    - 0.0000025 * np.asarray(mileage)), 2)


def expected_leads(log_mult: np.ndarray) -> np.ndarray:
    """Weekly lead (inquiry) rate. Leads respond to the same latent appeal as sales,
    including the unobserved vehicle frailty, so they are an observed proxy for it."""
    return LEADS_BASE * np.exp(LEADS_SENSITIVITY * np.clip(log_mult, -3, 3))


# Dealer action policy coefficients (weekly logits). Dealers react to weak lead
# flow and to poor listings, which confounds naive "did the fix help" comparisons.
POLICY = {
    "RESHOOT_PHOTOS": {"poor_quality": 2.0, "age_week": 0.20, "leads_z": -0.45},
    "COMPLETE_SPECS": {"missing": 0.25, "age_week": 0.12, "leads_z": -0.35},
    "ADD_INSPECTION_REPORT": {"older": 0.9, "age_week": 0.12, "leads_z": -0.35},
    "PRICE_DROP_REACTIVE": {"intercept": -3.2, "age_week": 0.18, "leads_z": -0.6},
}
SCHEDULED_DROP_WEEKS = (3, 6, 9)
# Dealers decide on tasks at a weekly review but carry them out 0..N days later
# (a photographer has to be booked, an inspection scheduled). A car can sell
# before its task is done. This is what makes immortal-time bias possible in
# an effect estimator, so the testbed must include it (v2.2). Price changes
# stay immediate.
ACTION_DELAY_MAX_DAYS = 6
# Stress scenario only (0 in the base world): dealers also act on the vehicle's
# *unobserved* frailty, i.e. on demand signals not in the data (showroom visits,
# phone calls). This breaks the no-unmeasured-confounding assumption of the
# causal estimates on purpose (dts.sim.scenarios).
POLICY_HIDDEN_FRAILTY = 0.0


def leads_z(leads: np.ndarray) -> np.ndarray:
    return (np.log1p(np.asarray(leads, dtype=float)) - np.log1p(LEADS_BASE)) / 0.5
