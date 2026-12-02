"""Portfolio-level summary of stalled units and modeled fix economics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.lib import (
    load_model_health,
    load_network_gaps,
    load_units,
    recompute_discount_comparison,
)


def main() -> None:
    st.title("Overview")
    units = load_units()
    health = load_model_health()
    gaps = load_network_gaps()
    decisions = units["decision"].value_counts()
    queue = units.loc[units["decision"] == "QUEUE_FIX"]
    first_row = st.columns(3)
    first_row[0].metric("Stalled units", f"{len(units):,}")
    first_row[1].metric("Queue fix", f"{int(decisions.get('QUEUE_FIX', 0)):,}")
    first_row[2].metric(
        "Queue + manager review",
        f"{int(decisions.get('QUEUE_FIX_AND_REVIEW', 0)):,}",
    )
    second_row = st.columns(3)
    second_row[0].metric(
        "Manager review",
        f"{int(decisions.get('FLAG_FOR_MANAGER_REVIEW', 0)):,}",
    )
    second_row[1].metric("Queued effort", f"{queue['effort'].sum():,.1f} pts")
    second_row[2].metric(
        "Predicted days saved",
        f"{queue['days_saved_rsf'].sum():,.0f} RSF",
        delta=f"{queue['days_saved_cox'].sum():,.0f} Cox",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Aging of stalled units")
        age_counts = (
            units["aging_bucket"]
            .value_counts()
            .reindex(["0-30", "31-60", "61-90", "90+"], fill_value=0)
            .rename_axis("Aging bucket")
            .reset_index(name="Units")
        )
        st.plotly_chart(
            px.bar(age_counts, x="Aging bucket", y="Units"),
            width="stretch",
        )
    with right:
        st.subheader("Decision breakdown")
        breakdown = (
            units["decision"]
            .value_counts()
            .rename_axis("Decision")
            .reset_index(name="Units")
        )
        st.plotly_chart(
            px.bar(breakdown, x="Decision", y="Units", color="Decision"),
            width="stretch",
        )

    st.subheader("Absolute attribution mix across stalled units")
    bucket_mix = health["fix"]["bucket_mix_absolute_share"]
    mix_frame = pd.DataFrame(
        [{"stalled fleet": "All stalled units", "bucket": key, "share": value}
         for key, value in bucket_mix.items()]
    )
    st.plotly_chart(
        px.bar(
            mix_frame,
            x="stalled fleet",
            y="share",
            color="bucket",
            barmode="stack",
            range_y=[0, 1],
            labels={"share": "Share of absolute attributed days"},
        ),
        width="stretch",
    )

    region = gaps["region_to_region"]
    price = gaps["price_band"]
    region_gap = region["gap_days"]
    price_gap = price["gap_days"]
    region_text = f"{region_gap:.1f}" if region_gap is not None else "n/a"
    price_text = f"{price_gap:.1f}" if price_gap is not None else "n/a"
    st.subheader("Synthetic network gaps")
    st.info(
        f"Dealer/region gap {region_text} days vs price-band gap {price_text} days. "
        f"{gaps['label']}"
    )
    if region_gap is not None and price_gap is not None and price_gap > region_gap:
        st.warning(
            "The synthetic price-band gap is larger than the region gap; this "
            "does not match the slide's directional story."
        )
    group_counts = [
        f"{item['group']}: n={item['n']}"
        for item in region["groups"]
    ]
    group_counts.extend(
        f"price {item['group']}: n={item['n']}" for item in price["groups"]
    )
    st.caption("Group sizes — " + " · ".join(group_counts))

    st.subheader("Fix-versus-discount context")
    economics = health["economics_assumption"]
    rate = st.number_input(
        "Dollars per effort point — ASSUMPTION",
        min_value=0.0,
        value=float(economics["effort_usd_per_point"]),
        step=5.0,
        format="%.2f",
    )
    matched = units.loc[
        (units["decision"] == "QUEUE_FIX")
        & units["discount_cost_usd_rsf"].notna()
    ]
    comparison = recompute_discount_comparison(
        matched["effort"].astype(float).tolist(),
        matched["discount_cost_usd_rsf"].astype(float).tolist(),
        rate,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Mean fix cost (comparable queue)",
        f"${comparison['mean_fix_cost_usd']:,.0f}"
        if comparison["mean_fix_cost_usd"] is not None
        else "n/a",
    )
    c2.metric(
        "Mean discount cost",
        f"${comparison['mean_discount_cost_usd']:,.0f}"
        if comparison["mean_discount_cost_usd"] is not None
        else "n/a",
    )
    c3.metric(
        "Break-even $ / effort point",
        f"${economics['break_even_usd_per_effort_point_mean']:,.0f}",
    )
    current_share = comparison["share_fix_cheaper"]
    if current_share is None:
        st.caption("No queued plans have a comparable discount benchmark.")
    else:
        st.caption(
            f"At ${rate:,.0f} per effort point, the fix is cheaper in "
            f"{current_share:.0%} of {comparison['n_comparable']} comparable "
            "queued plans. At the default $50 assumption, the stored comparison "
            f"is {economics['share_fix_cheaper_than_discount_at_default']:.0%}. "
            "Informational only, not a price recommendation."
        )


main()
