"""Core retention scoring, risk classification, exposure, consent, and heuristic logic.

All recommendation rules in this module are deterministic heuristics intended to
assist human retention analysts. They require human review before any outreach.
"""

from __future__ import annotations

import ast
import json
import math
from typing import Any, Iterable

try:
    import pandas as pd
except ImportError:  # pragma: no cover - allows core tests without pandas installed
    pd = None  # type: ignore[assignment]

DEFAULT_HIGH_RISK_THRESHOLD = 0.70
DEFAULT_MEDIUM_RISK_THRESHOLD = 0.40
HIGH_SPEND_THRESHOLD_USD = 1000.0

HIGH_RETURN_RATE_THRESHOLD = 0.25
DORMANT_RECENCY_DAYS_THRESHOLD = 90
LOW_CSAT_THRESHOLD = 3.0

CUST_TIER_LABELS = {
    "1": "Enterprise VIP",
    "2": "Gold",
    "3": "Standard",
}

EXPOSURE_PROXY_DISCLAIMER = (
    "Exposure Proxy = churn_probability * net_lifetime_spend_usd. "
    "This is a prioritization proxy only, NOT predicted recoverable revenue."
)

HEURISTIC_DISCLAIMER = (
    "Recommendations are deterministic heuristics based on customer features "
    "and require human review and approval before any campaign action."
)


def _is_missing(value: Any) -> bool:
    """Return True if value is None, NaN, or a blank string."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if pd is not None:
        try:
            result = pd.isna(value)
            if isinstance(result, bool):
                return result
        except (TypeError, ValueError):
            return False
    return False


def _to_optional_float(value: Any) -> float | None:
    """Convert value to float, returning None if missing or unparseable."""
    if _is_missing(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(parsed) else parsed


def validate_thresholds(high_threshold: float, medium_threshold: float) -> None:
    """Validate that 0.0 <= medium_threshold < high_threshold <= 1.0."""
    if not (0.0 <= medium_threshold < high_threshold <= 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 <= medium_threshold < high_threshold <= 1.0 "
            f"(got medium={medium_threshold}, high={high_threshold})."
        )


def derive_churn_probability(predicted_churned: Any, probability: Any) -> float:
    """Derive P(churned = 1) from BigQuery ML `predicted_churned` and `probability`.

    In BigQuery ML binary classification, `probability` is the probability of the
    predicted class (`predicted_churned`), not necessarily the positive churn class.
    """
    prob = _to_optional_float(probability)
    if prob is None or not (0.0 <= prob <= 1.0):
        raise ValueError(f"Invalid probability value: {probability!r}. Expected float in [0.0, 1.0].")

    if _is_missing(predicted_churned):
        raise ValueError("predicted_churned cannot be missing when deriving churn_probability.")

    if isinstance(predicted_churned, bool):
        label = 1 if predicted_churned else 0
    elif isinstance(predicted_churned, (int, float)):
        label = int(predicted_churned)
    elif isinstance(predicted_churned, str):
        normalized = predicted_churned.strip().lower()
        if normalized in {"1", "1.0", "true"}:
            label = 1
        elif normalized in {"0", "0.0", "false"}:
            label = 0
        else:
            raise ValueError(f"Unrecognized predicted_churned value: {predicted_churned!r}")
    else:
        raise ValueError(f"Unsupported predicted_churned type: {type(predicted_churned).__name__}")

    if label not in (0, 1):
        raise ValueError(f"predicted_churned must be 0 or 1 (got {predicted_churned!r}).")

    churn_prob = prob if label == 1 else (1.0 - prob)
    return round(min(1.0, max(0.0, churn_prob)), 6)


def classify_risk(
    churn_probability: float,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_RISK_THRESHOLD,
) -> str:
    """Classify a customer's churn probability into High, Medium, or Low risk."""
    validate_thresholds(high_threshold, medium_threshold)
    prob = _to_optional_float(churn_probability)
    if prob is None or not (0.0 <= prob <= 1.0):
        raise ValueError(f"churn_probability must be in [0.0, 1.0] (got {churn_probability!r}).")

    if prob >= high_threshold:
        return "High"
    if prob >= medium_threshold:
        return "Medium"
    return "Low"


def calculate_exposure_proxy(churn_probability: float, net_lifetime_spend_usd: float) -> float:
    """Estimate lifetime-spend exposure proxy = churn_probability * net_lifetime_spend_usd.

    This is an exposure proxy for prioritization only, NOT predicted recoverable revenue.
    Negative spend values (if any data-entry glitches remain) are clamped to 0.0.
    """
    prob = _to_optional_float(churn_probability)
    spend = _to_optional_float(net_lifetime_spend_usd)
    if prob is None or not (0.0 <= prob <= 1.0):
        raise ValueError(f"churn_probability must be in [0.0, 1.0] (got {churn_probability!r}).")
    if spend is None:
        return 0.0
    clean_spend = max(0.0, spend)
    return round(prob * clean_spend, 2)


def has_email_consent(email_opt_in: Any) -> bool:
    """Return True only when explicit email opt-in consent is present (fail-closed)."""
    if _is_missing(email_opt_in):
        return False
    if isinstance(email_opt_in, bool):
        return email_opt_in
    if isinstance(email_opt_in, (int, float)):
        return email_opt_in == 1
    if isinstance(email_opt_in, str):
        return email_opt_in.strip().lower() in {"1", "1.0", "true", "yes", "y"}
    return False


def parse_top_feature_attributions(raw_value: Any) -> list[dict[str, Any]]:
    """Parse BigQuery ML `top_feature_attributions` from JSON, Python literal, or list."""
    if _is_missing(raw_value):
        return []

    parsed: Any = raw_value
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text or text in {"[]", "null", "None"}:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return []

    if not isinstance(parsed, list):
        return []

    attributions: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        feature = item.get("feature")
        attribution = _to_optional_float(item.get("attribution"))
        if feature is None or attribution is None:
            continue
        attributions.append({"feature": str(feature), "attribution": attribution})

    attributions.sort(key=lambda entry: abs(entry["attribution"]), reverse=True)
    return attributions


def format_feature_attributions(attributions: list[dict[str, Any]]) -> str:
    """Format parsed feature attributions into a readable single-line summary."""
    if not attributions:
        return "Not provided in uploaded CSV"
    return ", ".join(f"{item['feature']} ({item['attribution']:+.3f})" for item in attributions)


def recommend_retention_action(
    risk_tier: str,
    email_opt_in: Any,
    recency_days: Any = None,
    return_rate: Any = None,
    escalated_tickets: Any = None,
    avg_csat_score: Any = None,
) -> dict[str, Any]:
    """Recommend a consent-aware heuristic retention action requiring human review."""
    if risk_tier not in {"High", "Medium", "Low"}:
        raise ValueError(f"Unsupported risk_tier: {risk_tier!r}")

    email_allowed = has_email_consent(email_opt_in)
    consent_status = "Opted In" if email_allowed else "Opt-Out / Missing (Email Blocked)"

    recency = _to_optional_float(recency_days)
    returns = _to_optional_float(return_rate)
    escalated = _to_optional_float(escalated_tickets)
    csat = _to_optional_float(avg_csat_score)

    has_support_friction = (escalated is not None and escalated >= 1) or (
        csat is not None and csat < LOW_CSAT_THRESHOLD
    )
    has_high_returns = returns is not None and returns >= HIGH_RETURN_RATE_THRESHOLD
    is_dormant = recency is not None and recency >= DORMANT_RECENCY_DAYS_THRESHOLD

    if risk_tier == "Low":
        action = "Monitor Only — No Immediate Outreach"
        channel = "None (Monitor)"
        reason = "Low churn risk below medium threshold"
    elif has_support_friction:
        reason_parts = []
        if escalated is not None and escalated >= 1:
            reason_parts.append(f"escalated_tickets={int(escalated)}")
        if csat is not None and csat < LOW_CSAT_THRESHOLD:
            reason_parts.append(f"avg_csat_score={csat:.2f} < {LOW_CSAT_THRESHOLD}")
        reason = "Support friction (" + ", ".join(reason_parts) + ")"
        if risk_tier == "High":
            action = "Priority Support Manager Callback & Service Recovery"
            channel = "Priority Support Callback"
        else:
            action = "Support Ticket Audit & Recovery Follow-Up"
            channel = "Email + In-App" if email_allowed else "In-App / Account Portal"
    elif has_high_returns:
        reason = f"High return rate (return_rate={returns:.1%} >= {HIGH_RETURN_RATE_THRESHOLD:.0%})"
        action = "Sizing / Quality Concierge & Exchange Credit"
        channel = "Email + In-App" if email_allowed else "In-App / Account Portal"
    elif is_dormant:
        reason = f"Dormant order recency (recency_days={int(recency)} >= {DORMANT_RECENCY_DAYS_THRESHOLD})"
        action = "Targeted Win-Back Offer"
        channel = "Email + In-App" if email_allowed else "On-Site / App Banner"
    elif risk_tier == "High":
        reason = "High churn probability without isolated single-friction trigger"
        action = "Account Check-In + Loyalty Offer"
        channel = "Email + In-App" if email_allowed else "In-App / Account Portal"
    else:
        reason = "Elevated medium churn probability"
        action = "Preventive Engagement Nudge"
        channel = "Email + In-App" if email_allowed else "On-Site / App Banner"

    return {
        "recommended_action": action,
        "recommended_channel": channel,
        "email_allowed": email_allowed,
        "email_consent_status": consent_status,
        "trigger_reason": reason,
        "human_review_required": True,
    }


def _map_tier_label(tier_code: Any) -> str:
    if _is_missing(tier_code):
        return "Unknown"
    key = str(tier_code).strip()
    if key.endswith(".0"):
        key = key[:-2]
    return CUST_TIER_LABELS.get(key, f"Tier {key}")


def process_predictions_records(
    records: Iterable[dict[str, Any]],
    columns: Iterable[str] | None = None,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_RISK_THRESHOLD,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate and enrich BigQuery ML prediction row dictionaries.

    Returns `(enriched_records, warnings)` sorted by exposure proxy descending.
    """
    validate_thresholds(high_threshold, medium_threshold)
    rows = [dict(row) for row in records]
    if not rows:
        raise ValueError("Uploaded CSV contains no customer rows.")

    col_set = set(columns) if columns is not None else set(rows[0].keys())
    missing_base = [col for col in ("customer_id", "net_lifetime_spend_usd") if col not in col_set]
    if missing_base:
        raise ValueError(f"Missing required column(s): {', '.join(missing_base)}")

    has_churn_prob_col = "churn_probability" in col_set
    has_bqml_pair = "predicted_churned" in col_set and "probability" in col_set
    if not has_churn_prob_col and not has_bqml_pair:
        raise ValueError(
            "CSV must include either 'churn_probability' or both "
            "'predicted_churned' and 'probability'."
        )

    warnings: list[str] = []
    if "email_opt_in" not in col_set:
        warnings.append(
            "Column 'email_opt_in' is missing; defaulting all customers to email consent blocked."
        )
    if "top_feature_attributions" not in col_set:
        warnings.append(
            "Column 'top_feature_attributions' is missing; driver explanations will show as unavailable."
        )
    if not has_churn_prob_col:
        warnings.append(
            "Derived 'churn_probability' from 'predicted_churned' and 'probability' "
            "(using 1 - probability when predicted_churned == 0)."
        )

    negative_spend_seen = False
    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if has_churn_prob_col:
            prob = _to_optional_float(row.get("churn_probability"))
            if prob is None or not (0.0 <= prob <= 1.0):
                raise ValueError(
                    f"Row {idx}: invalid churn_probability {row.get('churn_probability')!r}. "
                    "Expected value in [0.0, 1.0]."
                )
            churn_prob = round(prob, 6)
        else:
            churn_prob = derive_churn_probability(row.get("predicted_churned"), row.get("probability"))

        spend = _to_optional_float(row.get("net_lifetime_spend_usd"))
        if spend is None:
            raise ValueError("Column 'net_lifetime_spend_usd' contains non-numeric or missing values.")
        if spend < 0:
            negative_spend_seen = True

        email_opt_in = row.get("email_opt_in", 0) if "email_opt_in" in col_set else 0
        risk_tier = classify_risk(
            churn_prob, high_threshold=high_threshold, medium_threshold=medium_threshold
        )
        exposure = calculate_exposure_proxy(churn_prob, spend)
        attributions = parse_top_feature_attributions(row.get("top_feature_attributions"))
        rec = recommend_retention_action(
            risk_tier=risk_tier,
            email_opt_in=email_opt_in,
            recency_days=row.get("recency_days"),
            return_rate=row.get("return_rate"),
            escalated_tickets=row.get("escalated_tickets"),
            avg_csat_score=row.get("avg_csat_score"),
        )

        out = dict(row)
        out["email_opt_in"] = email_opt_in
        out["churn_probability"] = churn_prob
        out["net_lifetime_spend_usd"] = spend
        out["risk_tier"] = risk_tier
        out["lifetime_spend_exposure_usd"] = exposure
        out["parsed_attributions"] = attributions
        out["top_churn_drivers"] = format_feature_attributions(attributions)
        if "cust_tier_cd" in col_set:
            out["cust_tier_label"] = _map_tier_label(row.get("cust_tier_cd"))
        out.update(rec)
        enriched.append(out)

    if negative_spend_seen:
        warnings.append(
            "Negative 'net_lifetime_spend_usd' values detected and clamped to 0.0 for exposure proxy."
        )

    enriched.sort(
        key=lambda r: (r["lifetime_spend_exposure_usd"], r["churn_probability"]),
        reverse=True,
    )
    return enriched, warnings


def process_predictions_dataframe(
    df: Any,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = DEFAULT_MEDIUM_RISK_THRESHOLD,
) -> tuple[Any, list[str]]:
    """Validate and enrich a pandas DataFrame of BigQuery ML churn predictions."""
    if pd is None:
        raise ImportError("pandas is required for process_predictions_dataframe.")

    enriched_rows, warnings = process_predictions_records(
        df.to_dict(orient="records"),
        columns=df.columns,
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    )
    return pd.DataFrame(enriched_rows), warnings
