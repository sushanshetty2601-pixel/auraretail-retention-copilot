"""Unit tests for AuraRetail Retention Copilot core logic."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import unittest

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore[assignment]
    HAS_PANDAS = False

from src.retention_engine import (
    calculate_exposure_proxy,
    classify_risk,
    derive_churn_probability,
    format_feature_attributions,
    has_email_consent,
    parse_top_feature_attributions,
    process_predictions_dataframe,
    process_predictions_records,
    recommend_retention_action,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "sample_bqml_predictions.csv"


class TestRetentionEngine(unittest.TestCase):
    def test_derive_churn_probability_from_predicted_class(self) -> None:
        self.assertAlmostEqual(derive_churn_probability(1, 0.82), 0.82)
        self.assertAlmostEqual(derive_churn_probability(0, 0.82), 0.18)
        self.assertAlmostEqual(derive_churn_probability("0", "0.65"), 0.35)
        self.assertAlmostEqual(derive_churn_probability("1", 0.91), 0.91)
        self.assertAlmostEqual(derive_churn_probability(False, 0.75), 0.25)

    def test_derive_churn_probability_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            derive_churn_probability(2, 0.5)
        with self.assertRaises(ValueError):
            derive_churn_probability(1, 1.2)
        with self.assertRaises(ValueError):
            derive_churn_probability(None, 0.5)

    def test_risk_classification_default_and_custom_thresholds(self) -> None:
        self.assertEqual(classify_risk(0.70), "High")
        self.assertEqual(classify_risk(0.85), "High")
        self.assertEqual(classify_risk(0.699), "Medium")
        self.assertEqual(classify_risk(0.40), "Medium")
        self.assertEqual(classify_risk(0.399), "Low")

        self.assertEqual(classify_risk(0.62, high_threshold=0.60, medium_threshold=0.30), "High")
        self.assertEqual(classify_risk(0.35, high_threshold=0.60, medium_threshold=0.30), "Medium")
        self.assertEqual(classify_risk(0.25, high_threshold=0.60, medium_threshold=0.30), "Low")

    def test_invalid_thresholds_raise_error(self) -> None:
        with self.assertRaises(ValueError):
            classify_risk(0.5, high_threshold=0.40, medium_threshold=0.40)
        with self.assertRaises(ValueError):
            classify_risk(0.5, high_threshold=0.30, medium_threshold=0.50)

    def test_exposure_proxy_calculation(self) -> None:
        self.assertEqual(calculate_exposure_proxy(0.80, 2500.00), 2000.00)
        self.assertEqual(calculate_exposure_proxy(0.125, 1000.00), 125.00)
        self.assertEqual(calculate_exposure_proxy(0.75, -100.00), 0.0)
        self.assertEqual(calculate_exposure_proxy(0.75, float("nan")), 0.0)

    def test_consent_rules_block_email_when_absent(self) -> None:
        for absent_value in (0, 0.0, False, None, float("nan"), "", "0", "false", "no"):
            self.assertFalse(has_email_consent(absent_value))
            for risk in ("High", "Medium", "Low"):
                rec = recommend_retention_action(
                    risk_tier=risk,
                    email_opt_in=absent_value,
                    recency_days=120,
                    return_rate=0.30,
                    escalated_tickets=0,
                    avg_csat_score=4.0,
                )
                self.assertFalse(rec["email_allowed"])
                self.assertNotIn("email", rec["recommended_channel"].lower())
                self.assertNotIn("email", rec["recommended_action"].lower())
                self.assertTrue(rec["human_review_required"])

    def test_consent_rules_allow_email_when_opted_in(self) -> None:
        for opt_in in (1, True, "1", "true", "YES"):
            self.assertTrue(has_email_consent(opt_in))
        rec = recommend_retention_action(
            risk_tier="High",
            email_opt_in=1,
            recency_days=110,
            return_rate=0.05,
            escalated_tickets=0,
            avg_csat_score=4.2,
        )
        self.assertTrue(rec["email_allowed"])
        self.assertEqual(rec["recommended_channel"], "Email + In-App")
        self.assertIn("Win-Back", rec["recommended_action"])

    def test_feature_based_recommendation_heuristics(self) -> None:
        support_high = recommend_retention_action(
            risk_tier="High",
            email_opt_in=1,
            recency_days=20,
            return_rate=0.05,
            escalated_tickets=2,
            avg_csat_score=2.2,
        )
        self.assertEqual(support_high["recommended_channel"], "Priority Support Callback")
        self.assertIn("Callback", support_high["recommended_action"])

        returns_med = recommend_retention_action(
            risk_tier="Medium",
            email_opt_in=0,
            recency_days=30,
            return_rate=0.40,
            escalated_tickets=0,
            avg_csat_score=3.8,
        )
        self.assertIn("Concierge", returns_med["recommended_action"])
        self.assertEqual(returns_med["recommended_channel"], "In-App / Account Portal")

        low_risk = recommend_retention_action(
            risk_tier="Low",
            email_opt_in=1,
            recency_days=120,
            return_rate=0.50,
            escalated_tickets=1,
            avg_csat_score=2.0,
        )
        self.assertEqual(low_risk["recommended_channel"], "None (Monitor)")
        self.assertIn("Monitor Only", low_risk["recommended_action"])

    def test_attribution_parsing_variants(self) -> None:
        json_raw = '[{"feature":"recency_days","attribution":0.42},{"feature":"tenure_days","attribution":-0.11}]'
        parsed = parse_top_feature_attributions(json_raw)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["feature"], "recency_days")
        self.assertIn("recency_days (+0.420)", format_feature_attributions(parsed))

        py_raw = "[{'feature': 'return_rate', 'attribution': 0.35}]"
        self.assertEqual(parse_top_feature_attributions(py_raw)[0]["feature"], "return_rate")

        self.assertEqual(parse_top_feature_attributions(""), [])
        self.assertEqual(parse_top_feature_attributions(math.nan), [])
        self.assertEqual(parse_top_feature_attributions("not-valid-json"), [])
        self.assertEqual(format_feature_attributions([]), "Not provided in uploaded CSV")

    def test_process_sample_fixture_csv_records(self) -> None:
        with SAMPLE_CSV_PATH.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            columns = reader.fieldnames

        enriched, warnings = process_predictions_records(rows, columns=columns)
        self.assertEqual(len(enriched), len(rows))
        self.assertEqual(warnings, [])
        self.assertEqual({r["risk_tier"] for r in enriched}, {"High", "Medium", "Low"})

        blocked_rows = [r for r in enriched if not r["email_allowed"]]
        self.assertTrue(blocked_rows)
        for row in blocked_rows:
            self.assertNotIn("email", row["recommended_channel"].lower())

        self.assertGreaterEqual(
            enriched[0]["lifetime_spend_exposure_usd"],
            enriched[-1]["lifetime_spend_exposure_usd"],
        )

    def test_process_records_derives_churn_prob_and_warns_when_optional_cols_absent(self) -> None:
        rows = [
            {
                "customer_id": "CUST-TEST-1",
                "net_lifetime_spend_usd": 2000.0,
                "predicted_churned": 0,
                "probability": 0.25,
            },
            {
                "customer_id": "CUST-TEST-2",
                "net_lifetime_spend_usd": 1500.0,
                "predicted_churned": 1,
                "probability": 0.80,
            },
        ]
        enriched, warnings = process_predictions_records(rows)
        self.assertGreaterEqual(len(warnings), 3)
        top_row = enriched[0]
        self.assertEqual(top_row["customer_id"], "CUST-TEST-1")
        self.assertAlmostEqual(top_row["churn_probability"], 0.75)
        self.assertAlmostEqual(top_row["lifetime_spend_exposure_usd"], 1500.00)
        self.assertFalse(top_row["email_allowed"])

    def test_process_missing_required_columns_raises(self) -> None:
        with self.assertRaises(ValueError):
            process_predictions_records([{"customer_id": "CUST-1", "churn_probability": 0.5}])

    @unittest.skipUnless(HAS_PANDAS, "pandas is not installed in this Python environment")
    def test_process_sample_fixture_dataframe(self) -> None:
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
        enriched, warnings = process_predictions_dataframe(raw_df)
        self.assertEqual(len(enriched), len(raw_df))
        self.assertEqual(warnings, [])
        self.assertTrue({"High", "Medium", "Low"}.issubset(set(enriched["risk_tier"])))


if __name__ == "__main__":
    unittest.main()
