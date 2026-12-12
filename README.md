# AuraRetail Retention Copilot

> **Skill Ville Challenge Project** — Consent-aware customer retention triage built on top of the AuraRetail BigQuery ML churn model (`YOUR_PROJECT_ID.auraretail_ds.churn_boosted_tree_v1`).

AuraRetail Retention Copilot turns raw BigQuery ML `ML.EXPLAIN_PREDICT` churn scores into an auditable retention triage queue. It classifies customers into configurable risk tiers, calculates a **Lifetime-Spend Exposure Proxy**, explains churn drivers via `top_feature_attributions`, enforces `email_opt_in` consent, and outputs human-reviewed heuristic recommendations—all locally with **zero GCP API keys or service-account credentials required in the dashboard**.

---

## Learning Foundation & Challenge Context

This project was developed as an independent extension of **Project 1: A Day in the Life of an Agentic Data Scientist**, part of the Google Cloud Agentic Data Science learning series featured in **Code Vipassana Skill Ville**.

**Original Learning Resources:**
- Original Repository: https://github.com/AbiramiSukumaran/project-01-data-science-agent
- Original Agent Skill: https://github.com/AbiramiSukumaran/project-01-data-science-agent/blob/main/.agents/skills/auraretail-dsa-lab/SKILL.md
- Technical Tutorial: https://medium.com/google-cloud/a-day-in-the-life-of-an-agentic-data-scientist-building-end-to-end-churn-revenue-models-with-the-949b79c624d8

**My Extension:**

Building on the original customer churn and revenue intelligence workflow, I developed **AuraRetail Retention Copilot** as an independent application.

My contribution adds a consent-aware customer retention recommendation workflow, exposure estimation, customer-level churn explanations, an interactive Streamlit dashboard, and a dedicated Agent Skill.

This repository is independently maintained and does not modify or submit a pull request to the original project.

---

## Architecture

```mermaid
flowchart TD
    A["BigQuery ML Churn Model (churn_boosted_tree_v1)"] --> B["ML.EXPLAIN_PREDICT (sql/retention_scoring.sql)"]
    B --> C["Prediction CSV Export (or data/sample_bqml_predictions.csv)"]
    C --> D["Retention Copilot (app.py and src/retention_engine.py)"]
    D --> E["Risk Classification (High / Medium / Low)"]
    E --> F["Lifetime-Spend Exposure Proxy"]
    F --> G["Consent Validation (email_opt_in fail-closed)"]
    G --> H["Retention Recommendations (Deterministic Heuristics)"]
    H --> I["Mandatory Human Review"]
    I --> J["Approved CSV Export"]
```

### Upstream AuraRetail Assets Referenced (Not Copied)
This project integrates with the existing BigQuery objects created by AuraRetail Project 1 in your Google Cloud project (`YOUR_PROJECT_ID`):
- **Dataset:** `auraretail_ds`
- **Model:** `YOUR_PROJECT_ID.auraretail_ds.churn_boosted_tree_v1` (`BOOSTED_TREE_CLASSIFIER`, `INPUT_LABEL_COLS = ['churned']`)
- **Feature View:** `YOUR_PROJECT_ID.auraretail_ds.v_customer_churn_features` (filtered to high-spend customers with `net_lifetime_spend_usd >= 1000`)

### Configuring Your Google Cloud Project ID
- [`sql/retention_scoring.sql`](sql/retention_scoring.sql) currently references the author's workshop project ID (`gdp-event-l27oin`) directly in its `MODEL` and `FROM` clauses (`gdp-event-l27oin.auraretail_ds.churn_boosted_tree_v1` and `gdp-event-l27oin.auraretail_ds.v_customer_churn_features`). The SQL file does **not** use runtime parameters or template variables.
- **To run the scoring query in your own Google Cloud project:** open [`sql/retention_scoring.sql`](sql/retention_scoring.sql) (or paste it into BigQuery Studio) and manually replace `gdp-event-l27oin` with your own `YOUR_PROJECT_ID` before executing. Ensure `YOUR_PROJECT_ID.auraretail_ds.churn_boosted_tree_v1` and `YOUR_PROJECT_ID.auraretail_ds.v_customer_churn_features` already exist in that project.
- **Local dashboard usage:** [`app.py`](app.py) operates solely on uploaded CSV files (or the bundled synthetic fixture [`data/sample_bqml_predictions.csv`](data/sample_bqml_predictions.csv)) and does not require any GCP project ID, API key, or service-account credentials.

---

## Key Safeguards & Methodology

1. **Accurate `churn_probability` Derivation ([`sql/retention_scoring.sql`](sql/retention_scoring.sql) & [`src/retention_engine.py`](src/retention_engine.py)):**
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
├── screenshots/
│   ├── dashboard-overview.png            # Dashboard overview & KPI screenshot
│   ├── consent-aware-table.png           # Risk breakdown & prioritized queue screenshot
│   └── customer-explanation.png          # Customer-level explanation inspector screenshot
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

### 1. Create and Activate a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

With your virtual environment active:

```bash
python -m pip install -r requirements.txt
```

### 3. Run Automated Tests

```bash
python -m pytest -v
```

*(Alternatively, run with the Python standard library test runner: `python -m unittest discover -s tests -v`)*

### 4. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

No Google Cloud credentials or API keys are required to run the dashboard locally. By default, you can toggle **Load synthetic sample fixture** in the sidebar to evaluate the full interface immediately using [`data/sample_bqml_predictions.csv`](data/sample_bqml_predictions.csv).

---

## BigQuery → CSV → Dashboard Workflow

1. Open **BigQuery Studio** in your Google Cloud project (`YOUR_PROJECT_ID`).
2. Copy [`sql/retention_scoring.sql`](sql/retention_scoring.sql), replace `gdp-event-l27oin` with `YOUR_PROJECT_ID`, and execute the query.
   - Queries `YOUR_PROJECT_ID.auraretail_ds.v_customer_churn_features` where `net_lifetime_spend_usd >= 1000`.
   - Calls `ML.EXPLAIN_PREDICT` on `YOUR_PROJECT_ID.auraretail_ds.churn_boosted_tree_v1` with `STRUCT(3 AS top_k_features)`.
   - Serializes `top_feature_attributions` via `TO_JSON_STRING(...)` for clean CSV export.
3. Click **Save Results → CSV (local file)** in BigQuery Studio (keep real exports outside tracked Git paths; [`.gitignore`](.gitignore) ignores `exports/`, `data/exports/`, and `*bq-results*.csv`).
4. In the Streamlit sidebar at [http://localhost:8501](http://localhost:8501), upload your exported CSV, tune the **High** / **Medium** risk sliders, filter by region/tier/consent/spend, inspect `top_feature_attributions`, and click **Download Filtered Retention List (CSV)** for human review and approval.

---

## Agent Skill

This project includes a dedicated Antigravity / AI agent skill at [`.agents/skills/retention-copilot/SKILL.md`](.agents/skills/retention-copilot/SKILL.md) that guides an agent to validate prediction CSVs, explain churn drivers, respect `email_opt_in`, and enforce human sign-off prior to any campaign execution.

---

## Application Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/dashboard-overview.png)

Shows the Streamlit dashboard loaded with `sample_bqml_predictions.csv` (12 customers), configurable High/Medium risk threshold sliders in the sidebar, the Human Review and Exposure Proxy disclaimer banner, and summary KPIs (`Filtered Customers`, `High Risk`, `Medium / Low Risk`, `Lifetime-Spend Exposure Proxy`, and `High Risk Email Blocked`).

### Consent-Aware Customer Prioritization
![Consent-Aware Prioritized Table](screenshots/consent-aware-table.png)

Shows the **Customers by Risk Category** and **Lifetime-Spend Exposure Proxy (USD) by Risk** bar charts (highlighting 5 High-risk customers) above the **Prioritized Retention Queue (Human Review Required)** section, where customers are triaged by risk, exposure proxy, and `email_opt_in` consent.

### Customer-Level Churn Explanation
![Customer-Level Explanation Inspector](screenshots/customer-explanation.png)

Shows the **Customer-Level Explanation Inspector** for `CUST-900001` (`churn_probability = 0.892`, High risk, `$3,420.50` net lifetime spend, `$3,051.09` exposure proxy), enforcing `Opt-Out / Missing (Email Blocked)`, routing to `Priority Support Callback`, and displaying the parsed `top_feature_attributions` drivers (`escalated_tickets`, `avg_csat_score`, and `recency_days`).
