"""Filterable OOF stall queue and read-only queued-task download."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.lib import load_units, plain_edit


def main() -> None:
    st.title("Stalled Units Queue")
    units = load_units()
    decisions = sorted(units["decision"].dropna().unique().tolist())
    reasons = sorted(units["reason"].dropna().unique().tolist())
    buckets = sorted(units["top_bucket"].dropna().unique().tolist())
    confidences = sorted(units["confidence"].dropna().unique().tolist())
    makes = sorted(units["make"].dropna().unique().tolist())
    regions = sorted(units["region"].dropna().unique().tolist())
    ages = ["0-30", "31-60", "61-90", "90+"]

    with st.expander("Filters", expanded=True):
        row1 = st.columns(4)
        selected_decisions = row1[0].multiselect("Decision", decisions, default=decisions)
        selected_reasons = row1[1].multiselect("Reason", reasons, default=reasons)
        selected_buckets = row1[2].multiselect("Top bucket", buckets, default=buckets)
        selected_confidence = row1[3].multiselect(
            "Confidence", confidences, default=confidences
        )
        row2 = st.columns(4)
        selected_makes = row2[0].multiselect("Make", makes, default=makes)
        selected_regions = row2[1].multiselect("Region", regions, default=regions)
        selected_ages = row2[2].multiselect("Aging bucket", ages, default=ages)
        effort_max = float(units["effort"].max())
        effort_range = row2[3].slider(
            "Effort range", 0.0, max(1.0, effort_max), (0.0, max(1.0, effort_max))
        )

    filtered = units.loc[
        units["decision"].isin(selected_decisions)
        & units["reason"].isin(selected_reasons)
        & units["top_bucket"].isin(selected_buckets)
        & units["confidence"].isin(selected_confidence)
        & units["make"].isin(selected_makes)
        & units["region"].isin(selected_regions)
        & units["aging_bucket"].isin(selected_ages)
        & units["effort"].between(effort_range[0], effort_range[1])
    ].sort_values("days_on_lot", ascending=False)
    table_cols = [
        "vin_id", "days_on_lot", "decision", "reason", "top_bucket",
        "confidence", "make", "region", "aging_bucket", "effort",
    ]
    st.dataframe(
        filtered[table_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "days_on_lot": st.column_config.NumberColumn("Days on lot", format="%.0f"),
            "effort": st.column_config.NumberColumn("Effort", format="%.1f"),
        },
    )

    queued = units.loc[units["decision"] == "QUEUE_FIX"]
    tasks = pd.DataFrame(
        {
            "vin": queued["vin_id"],
            "make_model": queued["make"].astype(str) + " " + queued["model"].astype(str),
            "edits": queued["edits"].map(
                lambda values: "; ".join(plain_edit(str(value)) for value in values)
            ),
            "effort": queued["effort"],
            "rsf_days_saved": queued["days_saved_rsf"],
            "cox_days_saved": queued["days_saved_cox"],
            "confidence": queued["confidence"],
        }
    )
    st.download_button(
        "Download QUEUE_FIX tasks as CSV",
        tasks.to_csv(index=False).encode("utf-8"),
        file_name="queued_fix_tasks.csv",
        mime="text/csv",
    )
    if filtered.empty:
        st.info("No units match these filters.")
        return
    selected_vin = st.selectbox("Open a unit diagnosis", filtered["vin_id"].tolist())
    if st.button("Open Unit Diagnosis", type="primary"):
        st.session_state["selected_vin"] = selected_vin
        st.switch_page("views/unit_diagnosis.py")


main()
