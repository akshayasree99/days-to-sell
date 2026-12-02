"""Aggregated model performance, limits, and trust notes."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.lib import load_model_health, project_path


def main() -> None:
    st.title("Model Health & Trust")
    health = load_model_health()
    metrics = health["survival_metrics"]
    st.subheader("Metrics displayed")
    model_cols = st.columns(3)
    for column, model in zip(model_cols, ("RSF", "Cox", "Kaplan-Meier"), strict=True):
        values = metrics[model]
        with column:
            st.markdown(f"**{model}**")
            st.metric("IPCW C-index", f"{values['ipcw_c_index']:.3f}")
            st.metric("Integrated Brier Score", f"{values['integrated_brier_score']:.3f}")
            st.caption(
                "AUC @30 / 60 / 90 days: "
                + " / ".join(
                    f"{values['auc_at_30_60_90'][str(day)]:.3f}"
                    for day in (30, 60, 90)
                )
            )

    stall = health["oof_stall"]
    st.subheader("Out-of-fold stall flags")
    a, b, c = st.columns(3)
    a.metric("Flagged / unsold", f"{stall['n_flagged']} / {stall['n_unsold']}")
    b.metric("Precision", f"{stall['precision']:.1%}")
    c.metric("Recall / F1", f"{stall['recall']:.1%} / {stall['f1']:.3f}")
    st.caption(
        "Precision/recall/F1 are aggregate synthetic-label checks; per-unit truth "
        "is not included in the console bundle."
    )

    st.subheader("Calibration")
    calibration = project_path(health["figures"]["calibration"])
    if calibration.is_file():
        st.image(str(calibration), caption="Held-out calibration by horizon and score decile")
    else:
        st.warning("The precomputed calibration figure is unavailable.")

    fix = health["fix"]
    st.subheader("Fix validation")
    a, b, c = st.columns(3)
    a.metric("Queue false-comfort", f"{fix['false_comfort_queue_fix_only']:.1%}")
    b.metric("Oracle closability recall", f"{fix['oracle_closability_recall']:.1%}")
    c.metric("Selected RSF / true savings", f"{fix['selected_rsf_to_true_savings_ratio']:.2f}")
    st.caption(
        f"Candidate savings MAE: {fix['candidate_savings_mae_days']:.1f} days. "
        f"Mean peer agreement: {fix['mean_peer_agreement']:.0%}; high-confidence "
        f"explanations: {fix['high_confidence_explanations']}."
    )
    mix = pd.DataFrame(
        [
            {"Bucket": key.title(), "Absolute-share": value}
            for key, value in fix["bucket_mix_absolute_share"].items()
        ]
    )
    st.dataframe(mix, hide_index=True, width="stretch")

    st.subheader("What this cannot tell you")
    st.markdown(
        "- The inventory and all outcomes are synthetic; estimates are not guarantees.\n"
        "- There is no real-world outcome validation yet.\n"
        "- The price-led review path is only unit-tested; this run has no such review case.\n"
        "- The $50 per effort point conversion is an assumption, and the discount comparison is informational.\n"
        "- Per-unit explanations are noisy; no explanation in this run reached high confidence.\n"
        "- No photo-survey data is available, so the slide's Trust Gap photo-survey chart is not recreated."
    )
    st.subheader("How this would be validated on real data")
    st.markdown(
        "Backtest on historical cars with known outcomes; compare predicted with "
        "actual days on lot; then run an A/B test of queued fixes before using "
        "the outputs operationally."
    )


main()
