"""Read-only Days-to-Sell v2 console.

    python -m dts.serve.batch demo --as-of 2026-01-01 --explain     # writes data/v2/demo_decisions.parquet
    streamlit run app_v2/console.py

Reads exported decisions and the promoted bundle's JSON model card. It never
unpickles a bundle and needs no signing key. The "Live scoring" page sends
uploaded inventory records to the scoring API (``DTS_CONSOLE_API_URL`` and
``DTS_CONSOLE_API_KEY``) and shows the service's decisions; without those
settings it is disabled. Every number on screen is a synthetic-data estimate.
"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = Path(os.environ.get("DTS_CONSOLE_DECISIONS", ROOT / "data" / "v2" / "demo_decisions.parquet"))
MODELS = Path(os.environ.get("DTS_CONSOLE_MODELS", ROOT / "models" / "v2"))
API_URL = os.environ.get("DTS_CONSOLE_API_URL", "").rstrip("/")
API_KEY = os.environ.get("DTS_CONSOLE_API_KEY", "")
MAX_UPLOAD_ROWS = 5000
TASK_LABEL = {"RESHOOT_PHOTOS": "Re-shoot photos", "COMPLETE_SPECS": "Complete specs",
              "ADD_INSPECTION_REPORT": "Add inspection report"}
DECISION_HELP = {
    "QUEUE_FIX": "Do the listed tasks (best first).",
    "HOLDOUT_NO_ACTION": "Randomized holdout: deliberately no task, to measure real lift.",
    "REVIEW_PRICE": "Priced above market and no reliable non-price task: manager review.",
    "REVIEW_OTHER": "At risk, no task with reliable evidence: manager review.",
    "REVIEW_INPUT": "Unseen or out-of-range data: fix the input before acting.",
    "MONITOR": "No action today.",
}


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


@st.cache_data(show_spinner=False)
def load_decisions(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def model_card() -> dict | None:
    latest = MODELS / "bundles" / "LATEST"
    if not latest.is_file():
        return None
    return _json(MODELS / "bundles" / latest.read_text().strip() / "model_card.json")


def page_queue(d: pd.DataFrame) -> None:
    st.header("Action queue")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Units scored", f"{len(d):,}")
    c2.metric("Flagged stalls", f"{int(d['stall_flag'].sum()):,}")
    c3.metric("Tasks queued", f"{int((d['decision'] == 'QUEUE_FIX').sum()):,}")
    c4.metric("Manager reviews", f"{int(d['decision'].str.startswith('REVIEW').sum()):,}")
    dealers = sorted(d["dealer_id"].unique())
    pick = st.multiselect("Dealer", dealers)
    decisions = st.multiselect("Decision", list(DECISION_HELP), default=["QUEUE_FIX", "REVIEW_PRICE", "REVIEW_OTHER"])
    v = d[d["decision"].isin(decisions)] if decisions else d
    if pick:
        v = v[v["dealer_id"].isin(pick)]
    cols = ["vehicle_id", "dealer_id", "risk_tier", "p_no_sale_30d", "p_retail_before_aged_limit",
            "days_to_aged_limit", "decision", "tasks", "expected_value_usd"]
    st.dataframe(v.sort_values("p_no_sale_30d", ascending=False)[[c for c in cols if c in v]],
                 hide_index=True, width="stretch")


def page_unit(d: pd.DataFrame) -> None:
    st.header("Unit detail")
    ids = d.sort_values("p_no_sale_30d", ascending=False)["vehicle_id"].tolist()
    vid = st.selectbox("Vehicle", ids)
    r = d[d["vehicle_id"] == vid].iloc[0]
    st.subheader(f"{r['decision']}: {DECISION_HELP.get(r['decision'], '')}")
    c1, c2, c3 = st.columns(3)
    c1.metric("P(no retail sale in 30 days)", f"{r['p_no_sale_30d']:.0%}")
    c2.metric("P(retail sale before aged limit)", f"{r['p_retail_before_aged_limit']:.0%}")
    lo, hi = r.get("days_remaining_p10"), r.get("days_remaining_p90")
    c3.metric("Days to retail sale, 80% range",
              "—" if pd.isna(lo) else f"{lo:.0f}–{'>' if pd.isna(hi) else ''}{'' if pd.isna(hi) else f'{hi:.0f}'}")
    rows = []
    for t, label in TASK_LABEL.items():
        if r.get(f"{t}_applicable"):
            rows.append({"task": label, "model what-if (+pts P(sale ≤30 d))": round(100 * r[f"{t}_whatif_uplift"], 1),
                         "causal estimate": round(100 * r[f"{t}_effect_point"], 1),
                         "causal 90% lower bound": round(100 * r[f"{t}_effect_lcb"], 1),
                         "qualifies": bool(r[f"{t}_qualifies"])})
    if rows:
        st.caption("Task evidence (percentage points of P(retail sale within 30 days)).")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    exp = r.get("explanation")
    if isinstance(exp, str) and exp:
        e = json.loads(exp)
        st.caption(f"Explanation vs {e.get('n_peers', '?')} comparable cars that sold "
                   f"({e.get('tier', '')}; reliability: {e.get('reliability', 'n/a')})")
        st.write(e.get("narrative", ""))
        if e.get("group_days"):
            st.caption("Extra expected days by factor group (exact Shapley contrast vs peers).")
            st.bar_chart(pd.Series(e["group_days"], name="days"))
    if r.get("input_review_flags"):
        st.warning(f"Input review: {r['input_review_flags']}")


def page_health() -> None:
    st.header("Model health")
    card = model_card()
    if card is None:
        st.info("No promoted bundle.")
        return
    st.write(f"Selected model: **{card['selected_model']}**. Rule: {card['selection_rule']}")
    g = pd.DataFrame(card["gates"]["checks"]).T.reset_index(names="gate")
    st.dataframe(g, hide_index=True, width="stretch")
    st.subheader("Backtest (mean over origins)")
    st.dataframe(pd.DataFrame(card["backtest_summary"]).T.drop(columns=["_origins"], errors="ignore"),
                 width="stretch")
    st.subheader("Fix task gates")
    st.dataframe(pd.DataFrame(card["effect_gates"]).T, width="stretch")
    for name, title in (("fix_validation.json", "Fix vs ground truth (synthetic)"), ("stress.json", "Stress worlds"),
                        ("ceiling.json", "Discrimination ceiling")):
        data = _json(MODELS / name)
        if data:
            with st.expander(title):
                st.json(data, expanded=False)


def call_api(path: str, payload: dict, timeout: float = 120.0) -> dict:
    """POST JSON to the scoring API with the console's key; errors come back as {"error": ...}."""
    req = urllib.request.Request(f"{API_URL}{path}", data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-API-Key": API_KEY})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URL is operator configuration
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return {"error": json.loads(e.read()).get("error", f"HTTP {e.code}")}
        except ValueError:
            return {"error": f"HTTP {e.code}"}
    except (urllib.error.URLError, TimeoutError) as e:
        return {"error": f"scoring service unreachable ({type(e).__name__})"}


def records_from_upload(data: bytes, name: str) -> list[dict]:
    df = pd.read_parquet(io.BytesIO(data)) if name.endswith(".parquet") else pd.read_csv(io.BytesIO(data))
    df = df.head(MAX_UPLOAD_ROWS)
    recs = json.loads(df.to_json(orient="records", date_format="iso"))
    for r in recs:
        for k, v in list(r.items()):
            if isinstance(v, str) and k.endswith("_date"):
                r[k] = v[:10]
    return recs


def page_live() -> None:
    st.header("Live scoring")
    if not API_URL or not API_KEY:
        st.info("Live scoring is off. Set DTS_CONSOLE_API_URL (the Days-to-Sell service) and "
                "DTS_CONSOLE_API_KEY (a console key issued by the gateway) to enable it.")
        return
    st.caption(f"Service: {API_URL}. Upload request-format inventory (CSV or Parquet, one row per unit, "
               f"up to {MAX_UPLOAD_ROWS:,} rows). Decisions are logged by the service and are proposals until "
               "assigned in the dealer task queue.")
    as_of = st.date_input("Score as of")
    up = st.file_uploader("Inventory file", type=["csv", "parquet"])
    explain = st.checkbox("Explain at-risk units", value=True)
    if up is None or not st.button("Score"):
        return
    try:
        recs = records_from_upload(up.getvalue(), up.name)
    except Exception:  # noqa: BLE001 - any parse failure is a bad upload
        st.error("Could not read the file as CSV or Parquet.")
        return
    res = call_api("/v1/score", {"schema_version": "2", "as_of": str(as_of), "explain": explain, "records": recs})
    if "error" in res:
        st.error(f"Scoring failed: {res['error']}")
        return
    d = pd.DataFrame(res["decisions"])
    st.success(f"Bundle {res['bundle_version']}: {len(d)} scored, {len(res['rejected'])} rejected.")
    if len(d):
        st.dataframe(d[[c for c in ("vehicle_id", "dealer_id", "risk_tier", "p_no_sale_30d", "decision", "tasks",
                                     "priority_rank", "explanation_status") if c in d]],
                     hide_index=True, width="stretch")
    if res["rejected"]:
        st.dataframe(pd.DataFrame(res["rejected"]), hide_index=True, width="stretch")


def validation_status() -> None:
    """One-glance gate status, read from the model card and the saved validation JSON."""
    card = model_card()
    with st.expander("Validation status"):
        if card is None:
            st.write("No promoted bundle: no gates to show.")
            return
        checks = card["gates"]["checks"]
        failed = [k for k, v in checks.items() if not v.get("pass")]
        st.write(f"Detect gates: {len(checks) - len(failed)}/{len(checks)} pass"
                 + (f" (failing: {', '.join(failed)})" if failed else "") + ".")
        tasks = card.get("effect_gates", {})
        on = [t for t, g in tasks.items() if g.get("enabled")]
        st.write(f"Fix tasks enabled by effect gates: {', '.join(on) or 'none'}.")
        fv = _json(MODELS / "fix_validation.json")
        if fv and "v2_hybrid" in fv.get("policies", {}):
            h, o = fv["policies"]["v2_hybrid"], fv["policies"].get("oracle", {})
            share = h["net_value_usd"] / o["net_value_usd"] if o.get("net_value_usd") else None
            st.write(f"Fix vs simulator truth (seed 42): false comfort {h['false_comfort_rate']:.1%}, "
                     f"recall {h['recall_of_worthwhile_tasks']:.0%}"
                     + (f", {share:.0%} of oracle net value." if share is not None else "."))
        ea = (fv or {}).get("explanation_accuracy") or {}
        if ea.get("n"):
            hi = ea.get("by_reliability", {}).get("HIGH", {})
            st.write(f"Explanations vs simulator truth: top driver right {ea['top1_agreement']:.0%} of the time "
                     f"(HIGH reliability: {hi.get('top1_agreement', float('nan')):.0%}; "
                     f"naming the most common driver: {ea['baseline_most_common_driver']:.0%}).")
        st.caption("Validated on synthetic data only. A shadow period on real dealer data is required before use.")


try:  # standalone run; inside the suite's st.navigation the host app owns the page config
    st.set_page_config(page_title="Days-to-Sell v2", layout="wide")
except st.errors.StreamlitAPIException:
    pass
st.title("Days-to-Sell v2: stall risk, explanation, evidence-gated tasks")
st.info("Synthetic demo data. Probabilities are model estimates; tasks are proposals for a person to assign.")
validation_status()
page = st.sidebar.radio("Page", ["Action queue", "Unit detail", "Model health", "Live scoring"])
if page == "Model health":
    page_health()
elif page == "Live scoring":
    page_live()
elif not DECISIONS.is_file():
    st.warning("No decisions exported yet: run `python -m dts.serve.batch demo --explain`.")
else:
    data = load_decisions(str(DECISIONS))
    (page_queue if page == "Action queue" else page_unit)(data)
