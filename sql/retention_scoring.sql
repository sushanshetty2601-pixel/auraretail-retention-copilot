-- =============================================================================
-- AuraRetail Retention Copilot: High-Spend Churn Scoring & Explainability
-- =============================================================================
-- Uses the existing BigQuery ML model and feature view from Project 1:
--   Project : gdp-event-l27oin
--   Dataset : auraretail_ds
--   Model   : gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1
--   View    : gdp-event-l27oin.auraretail_ds.v_customer_churn_features
--
-- Notes:
--   1. `customer_id` is included as a passthrough column alongside the exact
--      22 training feature columns from `churn_boosted_tree_v1`.
--   2. In BigQuery ML binary classification, `probability` is the probability
--      of `predicted_churned` (the predicted class), NOT always class `1`.
--      `churn_probability` is therefore derived conditionally.
--   3. `top_feature_attributions` is serialized via TO_JSON_STRING so BigQuery
--      CSV exports preserve per-customer feature attributions cleanly.
--   4. Applies the existing high-spend threshold: net_lifetime_spend_usd >= 1000.
-- =============================================================================

SELECT
  customer_id,
  region,
  age_band,
  cust_tier_cd,
  primary_channel,
  chnl_src_id,
  tenure_days,
  email_opt_in,
  total_orders,
  adjusted_orders,
  return_rate,
  net_lifetime_spend_usd,
  avg_order_value_usd,
  recency_days,
  distinct_categories,
  total_tickets,
  escalated_tickets,
  avg_resolution_hours,
  avg_csat_score,
  web_events_90d,
  add_to_cart_90d,
  checkout_starts_90d,
  avg_session_sec_90d,
  predicted_churned,
  probability,
  CASE
    WHEN CAST(predicted_churned AS INT64) = 1 THEN ROUND(probability, 6)
    ELSE ROUND(1.0 - probability, 6)
  END AS churn_probability,
  TO_JSON_STRING(top_feature_attributions) AS top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1`,
  (
    SELECT
      customer_id,
      region,
      age_band,
      cust_tier_cd,
      primary_channel,
      chnl_src_id,
      tenure_days,
      email_opt_in,
      total_orders,
      adjusted_orders,
      return_rate,
      net_lifetime_spend_usd,
      avg_order_value_usd,
      recency_days,
      distinct_categories,
      total_tickets,
      escalated_tickets,
      avg_resolution_hours,
      avg_csat_score,
      web_events_90d,
      add_to_cart_90d,
      checkout_starts_90d,
      avg_session_sec_90d
    FROM `gdp-event-l27oin.auraretail_ds.v_customer_churn_features`
    WHERE net_lifetime_spend_usd >= 1000
  ),
  STRUCT(3 AS top_k_features)
)
ORDER BY churn_probability DESC, net_lifetime_spend_usd DESC;
