"""Streamlit dashboard for AuraRetail Retention Copilot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.retention_engine import (
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_MEDIUM_RISK_THRESHOLD,
    EXPOSURE_PROXY_DISCLAIMER,
    HEURISTIC_DISCLAIMER,
    HIGH_SPEND_THRESHOLD_USD,
    process_predictions_dataframe,
)

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "sample_bqml_predictions.csv"

st.set_page_config(
    page_title="AuraRetail Retention Copilot",
    page_icon="🛡️",
    layout="wide",
)


def _load_input_dataframe(uploaded_file, use_sample: bool) -> tuple[pd.DataFrame | None, str]:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), f"Uploaded CSV: `{uploaded_file.name}`"
    if use_sample and SAMPLE_CSV_PATH.exists():
        return pd.read_csv(SAMPLE_CSV_PATH), "Synthetic Sample Fixture (`data/sample_bqml_predictions.csv`)"
    return None, ""


def main() -> None:
    st.title("AuraRetail Retention Copilot")
    st.caption(
        "BigQuery ML (`gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1`) → "
        "CSV Export → Consent-Aware Retention Triage (Human Review Required)"
    )

    with st.sidebar:
        st.header("1. Load BigQuery ML CSV")
        uploaded_file = st.file_uploader(
            "Upload CSV from sql/retention_scoring.sql",
            type=["csv"],
            help="Export results from BigQuery ML.EXPLAIN_PREDICT as CSV and upload locally. No GCP credentials required.",
        )
        use_sample = st.checkbox(
            "Load synthetic sample fixture",
            value=uploaded_file is None,
            help="Uses synthetic test rows in data/sample_bqml_predictions.csv for local evaluation.",
        )

        st.header("2. Risk Thresholds")
        high_threshold = st.slider(
            "High Risk Threshold (churn_probability >=)",
            min_value=0.50,
            max_value=0.95,
            value=DEFAULT_HIGH_RISK_THRESHOLD,
            step=0.05,
        )
        medium_max = round(max(0.05, high_threshold - 0.05), 2)
        medium_default = min(DEFAULT_MEDIUM_RISK_THRESHOLD, medium_max)
        medium_threshold = st.slider(
            "Medium Risk Threshold (churn_probability >=)",
            min_value=0.05,
            max_value=medium_max,
            value=medium_default,
            step=0.05,
        )

        st.info(
            f"**High**: >= {high_threshold:.2f}\n\n"
            f"**Medium**: {medium_threshold:.2f} – < {high_threshold:.2f}\n\n"
            f"**Low**: < {medium_threshold:.2f}"
        )

    raw_df, source_label = _load_input_dataframe(uploaded_file, use_sample)
    if raw_df is None:
        st.info(
            "Upload a BigQuery ML prediction CSV from `sql/retention_scoring.sql` "
            "or enable **Load synthetic sample fixture** in the sidebar."
        )
        return

    try:
        scored_df, warnings = process_predictions_dataframe(
            raw_df,
            high_threshold=high_threshold,
            medium_threshold=medium_threshold,
        )
    except ValueError as exc:
        st.error(f"Input validation failed: {exc}")
        return

    st.success(f"Loaded {len(scored_df):,} customers from {source_label}")
    st.warning(f"**Human Review Required:** {HEURISTIC_DISCLAIMER} {EXPOSURE_PROXY_DISCLAIMER}")

    for note in warnings:
        st.info(note)

    # Sidebar filters (populated after schema validation)
    with st.sidebar:
        st.header("3. Filter Customers")
        selected_risks = st.multiselect(
            "Risk Category",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )

        if "region" in scored_df.columns:
            regions = sorted(scored_df["region"].dropna().astype(str).unique().tolist())
            selected_regions = st.multiselect("Region", options=regions, default=regions)
        else:
            selected_regions = None

        if "cust_tier_label" in scored_df.columns:
            tiers = sorted(scored_df["cust_tier_label"].dropna().astype(str).unique().tolist())
            selected_tiers = st.multiselect("Customer Tier", options=tiers, default=tiers)
        else:
            selected_tiers = None

        consent_filter = st.selectbox(
            "Email Consent Status",
            options=["All", "Opted In Only", "Email Blocked Only"],
            index=0,
        )

        min_spend_default = min(
            HIGH_SPEND_THRESHOLD_USD,
            float(scored_df["net_lifetime_spend_usd"].min()),
        )
        min_spend = st.number_input(
            "Minimum Net Lifetime Spend (USD)",
            min_value=0.0,
            value=float(min_spend_default),
            step=100.0,
        )
        customer_search = st.text_input("Search customer_id", value="").strip()

    filtered_df = scored_df[scored_df["risk_tier"].isin(selected_risks)].copy()
    if selected_regions is not None:
        filtered_df = filtered_df[filtered_df["region"].astype(str).isin(selected_regions)]
    if selected_tiers is not None:
        filtered_df = filtered_df[filtered_df["cust_tier_label"].astype(str).isin(selected_tiers)]
    if consent_filter == "Opted In Only":
        filtered_df = filtered_df[filtered_df["email_allowed"]]
    elif consent_filter == "Email Blocked Only":
        filtered_df = filtered_df[~filtered_df["email_allowed"]]
    filtered_df = filtered_df[filtered_df["net_lifetime_spend_usd"] >= min_spend]
    if customer_search:
        filtered_df = filtered_df[
            filtered_df["customer_id"].astype(str).str.contains(customer_search, case=False, na=False)
        ]

    # KPI summary
    high_count = int((filtered_df["risk_tier"] == "High").sum())
    medium_count = int((filtered_df["risk_tier"] == "Medium").sum())
    low_count = int((filtered_df["risk_tier"] == "Low").sum())
    total_exposure = float(filtered_df["lifetime_spend_exposure_usd"].sum())
    blocked_high_count = int(
        ((filtered_df["risk_tier"] == "High") & (~filtered_df["email_allowed"])).sum()
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Filtered Customers", f"{len(filtered_df):,}")
    col2.metric("High Risk", f"{high_count:,}")
    col3.metric("Medium / Low Risk", f"{medium_count:,} / {low_count:,}")
    col4.metric(
        "Lifetime-Spend Exposure Proxy",
        f"${total_exposure:,.2f}",
        help=EXPOSURE_PROXY_DISCLAIMER,
    )
    col5.metric("High Risk Email Blocked", f"{blocked_high_count:,}")

    if filtered_df.empty:
        st.info("No customers match the current filters.")
        return

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Customers by Risk Category")
        risk_counts = (
            filtered_df["risk_tier"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
        )
        st.bar_chart(risk_counts)

    with chart_col2:
        st.subheader("Lifetime-Spend Exposure Proxy (USD) by Risk")
        st.caption("Exposure proxy only (churn_probability x net_lifetime_spend_usd), not predicted recoverable revenue.")
        exposure_by_risk = (
            filtered_df.groupby("risk_tier")["lifetime_spend_exposure_usd"]
            .sum()
            .reindex(["High", "Medium", "Low"], fill_value=0.0)
        )
        st.bar_chart(exposure_by_risk)

    st.subheader("Prioritized Retention Queue (Human Review Required)")
    display_columns = [
        col
        for col in [
            "customer_id",
            "risk_tier",
            "churn_probability",
            "net_lifetime_spend_usd",
            "lifetime_spend_exposure_usd",
            "cust_tier_label",
            "region",
            "recency_days",
            "return_rate",
            "escalated_tickets",
            "avg_csat_score",
            "email_consent_status",
            "recommended_action",
            "recommended_channel",
            "trigger_reason",
            "top_churn_drivers",
            "human_review_required",
        ]
        if col in filtered_df.columns
    ]
    st.dataframe(filtered_df[display_columns], use_container_width=True, hide_index=True)

    export_df = filtered_df.drop(columns=["parsed_attributions"], errors="ignore")
    st.download_button(
        label="Download Filtered Retention List (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="auraretail_retention_recommendations.csv",
        mime="text/csv",
    )

    st.subheader("Customer-Level Explanation Inspector")
    selected_id = st.selectbox(
        "Select customer_id to inspect top_feature_attributions and heuristic rule",
        options=filtered_df["customer_id"].astype(str).tolist(),
    )
    customer_row = filtered_df[filtered_df["customer_id"].astype(str) == selected_id].iloc[0]

    detail_left, detail_right = st.columns(2)
    with detail_left:
        st.markdown(f"**Customer:** `{customer_row['customer_id']}`")
        st.markdown(f"**Risk Tier:** `{customer_row['risk_tier']}` (`churn_probability = {customer_row['churn_probability']:.3f}`)")
        st.markdown(
            f"**Net Lifetime Spend:** `${customer_row['net_lifetime_spend_usd']:,.2f}` | "
            f"**Exposure Proxy (not recoverable revenue):** `${customer_row['lifetime_spend_exposure_usd']:,.2f}`"
        )
        st.markdown(f"**Consent Status:** {customer_row['email_consent_status']}")
        st.markdown(f"**Recommended Action (Heuristic):** {customer_row['recommended_action']}")
        st.markdown(f"**Recommended Channel:** `{customer_row['recommended_channel']}`")
        st.markdown(f"**Rule Trigger:** {customer_row['trigger_reason']}")

    with detail_right:
        attributions = customer_row["parsed_attributions"]
        st.markdown("**Model Feature Attributions (`top_feature_attributions`)**")
        if attributions:
            attr_df = pd.DataFrame(attributions)
            st.dataframe(attr_df, use_container_width=True, hide_index=True)
        else:
            st.info("No `top_feature_attributions` available for this customer row.")


if __name__ == "__main__":
    main()
