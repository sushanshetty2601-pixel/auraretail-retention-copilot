# AuraRetail Retention Copilot

> **Skill Ville Challenge Project** — Consent-aware customer retention triage built on top of the AuraRetail BigQuery ML churn model (`gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1`).

AuraRetail Retention Copilot turns raw BigQuery ML `ML.EXPLAIN_PREDICT` churn scores into an auditable retention triage queue. It classifies customers into configurable risk tiers, calculates a **Lifetime-Spend Exposure Proxy**, explains churn drivers via `top_feature_attributions`, enforces `email_opt_in` consent, and outputs human-reviewed heuristic recommendations—all locally with **zero GCP API keys or service-account credentials required in the dashboard**.

---

## Architecture

```mermaid
flowchart LR
    BQ["BigQuery ML Model\n(gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1)"] --> SQL["sql/retention_scoring.sql\nML.EXPLAIN_PREDICT on v_customer_churn_features\n(net_lifetime_spend_usd >= 1000)"]
    SQL --> CSV["BigQuery CSV Export\n(or data/sample_bqml_predictions.csv)"]
    CSV --> APP["Streamlit Dashboard (app.py)\n& Retention Engine (src/retention_engine.py)"]
    APP --> TRIAGE["Risk Tiers, Exposure Proxy,\nConsent-Safe Heuristics & Top Drivers"]
    TRIAGE --> HUMAN["Human Review & Approval\n(Download Filtered CSV)"]
```

### Upstream AuraRetail Assets Referenced (Not Copied)
This project integrates with the existing BigQuery objects created by AuraRetail Project 1:
- **Project:** `gdp-event-l27oin`
- **Dataset:** `auraretail_ds`
- **Model:** `churn_boosted_tree_v1` (`BOOSTED_TREE_CLASSIFIER`, `INPUT_LABEL_COLS = ['churned']`)
- **Feature View:** `v_customer_churn_features` (with high-spend threshold `net_lifetime_spend_usd >= 1000`)

---

## Key Safeguards & Methodology

1. **Accurate `churn_probability` Derivation (`sql/retention_scoring.sql` & `src/retention_engine.py`):**
   In BigQuery ML binary classification, `probability` represents the probability of the *predicted class* (`predicted_churned`), not always class `1`. Both the SQL query and Python loader compute:
   - `churn_probability = probability` when `predicted_churned == 1`
   - `churn_probability = 1.0 - probability` when `predicted_churned == 0`
2. **Exposure Proxy Disclaimer:**
   `lifetime_spend_exposure_usd = churn_probability * net_lifetime_spend_usd` is clearly labeled throughout the UI and exports as a **Lifetime-Spend Exposure Proxy (USD)** for prioritization only—**not** predicted recoverable revenue.
3. **Fail-Closed Email Consent (`email_opt_in`):**
   Email outreach is never recommended when `email_opt_in` is `0`, `False`, empty, or missing. Customers without explicit email consent are routed only to non-email channels (`Priority Support Callback`, `In-App / Account Portal`, or `On-Site / App Banner`).
4. **Heuristics Require Human Review:**
   Recommendations use transparent deterministic thresholds on `recency_days` (`>= 90`), `return_rate` (`>= 0.25`), `escalated_tickets` (`>= 1`), and `avg_csat_score` (`< 3.0`), and always flag `human_review_required = True`.

---

## Repository Structure

```text
auraretail-retention-copilot/
├── .agents/
│   └── skills/
│       └── retention-copilot/
│           └── SKILL.md                  # AI agent playbook for retention triage & safety rules
├── data/
│   └── sample_bqml_predictions.csv       # Synthetic test fixture matching sql/retention_scoring.sql
├── sql/
│   └── retention_scoring.sql             # BigQuery ML.EXPLAIN_PREDICT query (high-spend >= $1,000)
├── src/
│   ├── __init__.py
│   └── retention_engine.py               # Validation, probability derivation, exposure, consent & rules
├── tests/
│   └── test_retention_engine.py          # Unit tests for risk, recommendations, consent & exposure
├── .gitignore                            # Blocks credentials, .env files, and real customer exports
├── app.py                                # Local Streamlit retention triage dashboard
├── README.md
└── requirements.txt
```

---

## Installation & Running Locally

### 1. Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Automated Tests

```bash
python -m pytest -v
```

*(Or with standard library unittest: `python -m unittest discover -s tests -v`)*

### 3. Launch Dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

No Google Cloud credentials or API keys are required to run the dashboard locally. By default, you can toggle **Load synthetic sample fixture** in the sidebar to evaluate the full interface immediately using `data/sample_bqml_predictions.csv`.

---

## BigQuery → CSV → Dashboard Workflow

1. Open **BigQuery Studio** in project `gdp-event-l27oin`.
2. Run [`sql/retention_scoring.sql`](sql/retention_scoring.sql).
   - Queries `gdp-event-l27oin.auraretail_ds.v_customer_churn_features` where `net_lifetime_spend_usd >= 1000`.
   - Calls `ML.EXPLAIN_PREDICT` on `gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1` with `STRUCT(3 AS top_k_features)`.
   - Serializes `top_feature_attributions` via `TO_JSON_STRING(...)` for clean CSV export.
3. Click **Save Results → CSV (local file)** in BigQuery Studio (keep real exports outside tracked Git paths; `.gitignore` ignores `exports/`, `data/exports/`, and `*bq-results*.csv`).
4. In the Streamlit sidebar, upload your exported CSV, tune the **High** / **Medium** risk sliders, filter by region/tier/consent/spend, inspect `top_feature_attributions`, and click **Download Filtered Retention List (CSV)** for human approval.

---

## Agent Skill

This project includes a dedicated Antigravity / AI agent skill at [`.agents/skills/retention-copilot/SKILL.md`](.agents/skills/retention-copilot/SKILL.md) that guides an agent to validate prediction CSVs, explain churn drivers, respect `email_opt_in`, and enforce human sign-off prior to any campaign execution.

---

## Screenshot Instructions (For Challenge Submission)

Capture these 3 screenshots after running `streamlit run app.py`:
1. **Dashboard Overview & KPIs:** Full view showing the Human Review warning banner, KPI cards (including Lifetime-Spend Exposure Proxy), and Risk Category bar charts.
2. **Consent-Aware Prioritized Table:** Filtered view demonstrating High-Risk customers where `email_opt_in = 0` routes to non-email channels (`Priority Support Callback` / `In-App / Account Portal`) instead of email.
3. **Customer-Level Explanation Inspector:** Bottom inspector panel showing a selected customer's `churn_probability`, heuristic trigger reason, and parsed `top_feature_attributions` table.
