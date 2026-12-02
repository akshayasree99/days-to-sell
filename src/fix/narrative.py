"""Template-based, non-promissory Fix-plan explanations."""

from __future__ import annotations

from typing import Any


REASON_TEXT = {
    "NO_MODEL_GAP": "The predicted gap is within the allowed tolerance.",
    "NO_FEASIBLE_NON_PRICE_FIX": (
        "No enumerated non-price action is predicted to reach the safety target."
    ),
    "EFFORT_ABOVE_BUDGET": (
        "A safety-target-closing non-price action exists, but its effort exceeds the budget."
    ),
    "SAVINGS_BELOW_MIN": (
        "No action within the effort budget is predicted to save at least 5 days."
    ),
    "PARTIAL_FIX": (
        "A non-price action is predicted to save at least 5 days, but a manager "
        "must review the remaining target gap."
    ),
    "MODELS_DISAGREE": (
        "RSF predicts the action reaches the safety target, but Cox does not; "
        "manager confirmation is needed."
    ),
    "PRICE_LED_NO_NONPRICE_CLOSE": (
        "Price is the largest explanation bucket, and no non-price action is "
        "predicted to reach the safety target."
    ),
}


def _edit_text(edits: list[str] | tuple[str, ...]) -> str:
    if not edits:
        return "no feature edits"
    rendered = []
    for edit in edits:
        feature, values = edit.split(":", maxsplit=1)
        name = feature.replace("_", " ")
        old, new = values.split("->", maxsplit=1)

        def display(value: str) -> str:
            stripped = value.strip()
            if stripped in {"True", "False"}:
                return "yes" if stripped == "True" else "no"
            number = float(stripped)
            if feature in {"photo_count", "angle_coverage", "missing_specs_count"}:
                return f"{number:.0f}"
            if feature == "photo_quality_score":
                return f"{number:.2f}"
            return f"{number:.1f}"

        rendered.append(f"{name} {display(old)} -> {display(new)}")
    return " and ".join(rendered)


def render_fix_narrative(plan: dict[str, Any]) -> str:
    """Render a concise plan using only predicted values and observed edits."""
    decision = str(plan["decision"])
    before = float(plan["T_hat_before"])
    after = float(plan["T_hat_after"])
    target = float(plan["T_target"])
    saved = float(plan["days_saved_rsf"])
    effort = float(plan["effort"])
    edits = list(plan.get("edits") or [])
    peer_mean = float(plan.get("T_target_peer_mean", target))
    target_text = (
        f"Comparable on-time cars average about {peer_mean:.0f} predicted days; "
        f"the planning target is {target:.0f} days."
    )

    if decision == "QUEUE_FIX":
        action = _edit_text(edits)
        text = (
            f"Queue: {action} (effort {effort:.1f}). {target_text} Predicted typical "
            f"time-to-sell for comparable cars changes from {before:.0f} to "
            f"{after:.0f} days (about {saved:.0f} days; model estimate). "
            "Asking price unchanged."
        )
    else:
        reason = REASON_TEXT.get(
            str(plan["reason"]),
            "Manager review is recommended because the plan did not meet the queue rule.",
        )
        if plan["reason"] == "MODELS_DISAGREE":
            action_label = "RSF-closing candidate for manager confirmation"
        elif plan["reason"] == "NO_MODEL_GAP":
            action_label = "Candidate action"
        else:
            action_label = "Closest partial fix"
        text = (
            f"Manager review ({plan['reason']}): {reason} {target_text} "
            f"{action_label}: {_edit_text(edits)} (effort {effort:.1f}; predicted "
            f"typical time-to-sell for comparable cars {before:.0f} to {after:.0f} "
            f"days, about {saved:.0f} predicted days saved). Asking price unchanged."
        )
        equivalent = plan.get("price_cut_equivalent_pct")
        if equivalent is None:
            benchmark = plan.get("price_cut_benchmark", {}).get("rsf", {})
            if benchmark and not benchmark.get("closes_target", False):
                text += (
                    " No price-cut search point reached the target down to the "
                    "sold-car 5th-percentile benchmark; this analysis is "
                    "informational, not a recommendation."
                )
            else:
                text += (
                    " Informational price-cut equivalent not computed yet; this "
                    "is not a recommendation."
                )
        else:
            if abs(float(equivalent)) <= 1e-12:
                text += (
                    " Informational for the manager, not a recommendation: the "
                    "RSF already meets the target at the current ask (0.0% "
                    "price-cut equivalent)."
                )
            else:
                text += (
                    f" Informational for the manager, not a recommendation: the "
                    f"synthetic RSF price-cut equivalent is {float(equivalent):.1f}% "
                    "of ask."
                )
    if "will sell" in text.lower():
        raise AssertionError("Fix narratives must not promise a sale outcome.")
    return text
