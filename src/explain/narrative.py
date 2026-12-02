"""Template-based, non-causal language for contrastive explanations."""

from __future__ import annotations

from typing import Any


DISPLAY_BUCKETS = (
    ("photo", "Photos"),
    ("listing", "Listing"),
    ("price", "Price position"),
    ("other", "Vehicle context"),
)


def _format_value(feature: str, value: Any) -> str:
    if feature in {"has_inspection_report", "has_warranty_info"}:
        if isinstance(value, str) and "/" in value:
            return value
        return "yes" if bool(value) else "no"
    if feature in {"photo_count", "angle_coverage", "missing_specs_count", "age_months", "mileage"}:
        return f"{float(value):.0f}"
    if feature == "price_position":
        return f"{float(value):+.1%} vs fair value"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _driver_text(drivers: list[dict[str, Any]], limit: int = 3) -> str:
    parts = []
    for driver in drivers[:limit]:
        feature = driver["feature"]
        parts.append(
            f"{feature.replace('_', ' ')} "
            f"{_format_value(feature, driver['x_value'])} vs "
            f"{_format_value(feature, driver['peer_mean'])} "
            f"({float(driver['phi_days']):+,.1f} d)"
        )
    return "; ".join(parts)


def render_narrative(record: dict[str, Any]) -> str:
    """Render a concise, cautious narrative for one stalled inventory row."""
    vin = str(record["vin_id"])
    age = float(record.get("age", 0.0))
    n_peers = int(record.get("n_peers", 0))
    if not record.get("explanation_available", n_peers > 0):
        return (
            f"Vehicle {vin} has been on lot {age:.0f} days, but no eligible "
            "on-time peer was available for a contrastive explanation."
        )

    delta = float(record["T_hat_x"]) - float(record["T_hat_ref"])
    direction = "slower" if delta >= 0 else "faster"
    used_rmst = bool(record.get("used_rmst", False))
    time_label = "restricted-mean time" if used_rmst else "median time"
    lines = [
        f"On lot {age:.0f} days; the model predicts about {abs(delta):.1f} days "
        f"{direction} {time_label} than comparable cars that sold on time."
    ]

    top_bucket = str(record["top_bucket"])
    top_agreement = int(round(float(record.get("peer_agreement", 0.0)) * n_peers))
    consistency = str(record.get("peer_consistency", "low"))
    lines.append(
        f"Main associated bucket: {top_bucket}. Peer-based confidence: {consistency} "
        f"({top_agreement}/{n_peers} peers agree; maximum between-peer bucket "
        f"standard deviation {float(record.get('max_phi_std', 0.0)):.1f} days)."
    )
    driver_map = record.get("top_drivers", {})
    for bucket, label in DISPLAY_BUCKETS:
        phi = float(record.get(f"phi_{bucket}", 0.0))
        drivers = driver_map.get(bucket, [])
        detail = _driver_text(drivers)
        line = f"{label}: {phi:+.1f} predicted days"
        if detail:
            line += f" ({detail})"
        lines.append(line + ".")
    if used_rmst:
        lines.append(
            "A restricted-mean estimate was used because at least one median "
            "prediction was capped at the model horizon."
        )
    lines.append(
        "These are model-associated differences, not evidence that any feature "
        "caused the longer time on lot."
    )
    return " ".join(lines)
