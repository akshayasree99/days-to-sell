"""Three-part DETECT, EXPLAIN, FIX diagnosis for one stalled VIN."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.lib import (
    feature_bucket,
    format_days_saved_range,
    load_survival_curves,
    load_units,
    parse_json_list,
    plain_edit,
    reason_plain_text,
)
from src.common.config import STALL_SURVIVAL_THRESHOLD


def _show_diagnosis(row: pd.Series, curves: pd.DataFrame) -> None:
    st.header(f"{row['make']} {row['model']} {row['trim']} · {row['vin_id']}")
    st.caption(
        f"{row['region']} · {row['season']} · {row['mileage']:,.0f} miles · "
        f"asking price ${row['price_ask']:,.0f}"
    )
    detect, explain, fix = st.tabs(["DETECT", "EXPLAIN", "FIX"])
    with detect:
        st.subheader("Time-on-lot risk")
        a, b, c = st.columns(3)
        a.metric("Days on lot", f"{row['days_on_lot']:.0f}")
        b.metric("Predicted survival at current age", f"{row['S_hat_age']:.1%}")
        c.metric("Predicted median time", f"{row['T_hat']:.0f} days")
        st.caption(
            f"The dashed line is the configured stall threshold "
            f"({STALL_SURVIVAL_THRESHOLD:.0%}); curves are RSF model estimates."
        )
        unit_curves = curves.loc[curves["vin_id"] == row["vin_id"]]
        figure = px.line(
            unit_curves,
            x="day",
            y="S_hat",
            color="curve_type",
            labels={"day": "Days", "S_hat": "Predicted survival", "curve_type": "Curve"},
        )
        figure.add_vline(x=float(row["days_on_lot"]), line_dash="dash", line_color="black")
        figure.add_hline(
            y=STALL_SURVIVAL_THRESHOLD,
            line_dash="dot",
            line_color="firebrick",
        )
        st.plotly_chart(figure, width="stretch")
    with explain:
        st.subheader("Contrast with comparable on-time cars")
        labels = ["photo", "listing", "price", "other"]
        phi = [float(row[f"phi_{bucket}"]) for bucket in labels]
        std = [float(row[f"phi_{bucket}_std"]) for bucket in labels]
        chart_data = pd.DataFrame({"bucket": labels, "phi": phi, "std": std})
        st.plotly_chart(
            px.bar(
                chart_data,
                x="bucket",
                y="phi",
                error_y="std",
                labels={"phi": "Predicted days associated with bucket"},
            ),
            width="stretch",
        )
        first, second, third = st.columns(3)
        first.metric("Top bucket", str(row["top_bucket"]).title())
        second.metric("Peer agreement", f"{float(row['peer_agreement']):.0%}")
        second.caption(f"{row['peer_consistency'].title()} explanation confidence")
        third.metric(
            "Price position vs estimated fair value",
            f"{float(row['price_position']):+.1%}",
        )
        st.caption(
            "A price-position bucket is not by itself a label that the asking "
            "price is too high; values within a few percent can still reflect "
            "model and fair-value uncertainty."
        )
        for bucket in labels:
            drivers = parse_json_list(row[f"top_drivers_{bucket}"])
            with st.expander(f"{bucket.title()} feature drivers", expanded=False):
                if not drivers:
                    st.write("No feature drilldown was available.")
                for driver in drivers:
                    st.write(
                        f"- {driver['feature'].replace('_', ' ')}: "
                        f"{driver['x_value']} vs peer value {driver['peer_mean']} "
                        f"({float(driver['phi_days']):+.1f} predicted days)"
                    )
        st.markdown("**Explanation narrative**")
        st.write(row["explanation_narrative"])
    with fix:
        st.subheader("Non-price action plan")
        if row["decision"] == "QUEUE_FIX":
            st.success(f"{row['decision']} · {row['confidence']} confidence")
        elif row["decision"] == "QUEUE_FIX_AND_REVIEW":
            st.warning(f"{row['decision']} · {row['confidence']} confidence")
        else:
            st.info(f"{row['decision']} · {row['confidence']} confidence")
        st.write(f"**Reason:** {reason_plain_text(str(row['reason']))}")
        if row["reason"] == "NO_MODEL_GAP":
            st.info(
                "Unexplained by listing data: this car has sat far longer than "
                "comparable cars, but its photos and listing match on-time peers. "
                "Likely factors outside the model (condition, local demand); "
                "manager review."
            )
        elif row["fix_narrative"]:
            st.write(row["fix_narrative"])
        st.write(
            "**Predicted typical time-to-sell for comparable cars:** "
            f"RSF {row['T_hat_before']:.0f} → {row['T_hat_after']:.0f} days; "
            f"Cox {row['cox_T_hat_before']:.0f} → {row['cox_T_hat_after']:.0f} days."
        )
        st.write(
            "**Days saved:** "
            + format_days_saved_range(row["days_saved_rsf"], row["days_saved_cox"])
        )
        st.write(
            f"**Target:** comparable on-time cars average about "
            f"{row['T_target']:.0f} days. **Effort:** {row['effort']:.1f} points."
        )
        st.info("Asking price unchanged.")
        edits = parse_json_list(row["edits"])
        edit_efforts = parse_json_list(row["edit_efforts"])
        if edits:
            for item in edit_efforts:
                bucket = feature_bucket(str(item["feature"]))
                phi_value = float(row[f"phi_{bucket}"]) if bucket else 0.0
                aligned = phi_value > 0
                st.checkbox(
                    f"{plain_edit(str(item['edit']))} "
                    f"(effort {float(item['effort_points']):.1f})",
                    value=True,
                    disabled=True,
                )
                tag = "explanation-aligned" if aligned else "not blamed by the explanation"
                st.caption(
                    f"{tag} · {bucket or 'unmapped'} bucket phi {phi_value:+.1f} days"
                )
        else:
            st.write("No non-price edits selected.")
        price_cut = row["price_cut_equivalent_pct"]
        if row["reason"] == "NO_MODEL_GAP":
            st.caption("The model sees no gap vs on-time peers.")
        elif pd.notna(price_cut):
            st.caption(
                f"Informational price-cut equivalent: {float(price_cut):.1f}% of ask; "
                "not a recommendation."
            )


def main() -> None:
    st.title("Unit Diagnosis")
    units = load_units()
    curves = load_survival_curves()
    vins = units["vin_id"].astype(str).tolist()
    query_vin = st.query_params.get("vin")
    preferred = st.session_state.get("selected_vin", query_vin or vins[0])
    index = vins.index(preferred) if preferred in vins else 0
    selected = st.selectbox("Stalled unit", vins, index=index, key="diagnosis_vin")
    st.session_state["selected_vin"] = selected
    row = units.loc[units["vin_id"] == selected].iloc[0]
    _show_diagnosis(row, curves)


main()
