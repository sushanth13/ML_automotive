# Automotive Lead Conversion Platform

A FastAPI + scikit-learn application that predicts whether an automotive marketing touchpoint will achieve a qualified marketing milestone (`qualified_marketing_milestone_achieved`), ranks leads into actionable priority tiers, and exposes live model diagnostics.

> See **[DOCUMENTATION.md](DOCUMENTATION.md)** for full dataset documentation, root-cause analysis of the original 75.55% accuracy / 2.09% recall issue, training & cross-validation methodology, results tables, and API reference.

---

## Live Application Screenshots

### Main Prediction & Analytics Dashboard (`/`)
![Automotive Lead Conversion Dashboard](images/app_dashboard.png)

### Model Comparative Analytics (`/model-analytics`)
![Model Comparative Analytics Leaderboard](images/app_model_analytics.png)

### Feature Schema & Train/Serve Parity (`/features`)
![Feature Schema Reference Page](images/app_features.png)

### Empirical Conversion Insights (`/insights`)
![Empirical Conversion Insights Page](images/app_insights.png)

---

## Model Evaluation & Diagnostic Charts

### Why Raw Accuracy Misled vs. Recall, F1, ROC-AUC & PR-AUC
![Model Comparison Before and After](images/model_comparison_before_after.png)

### Champion Diagnostics: Confusion Matrix, ROC & Precision-Recall Curves
![Champion Confusion Matrix, ROC, and PR Curves](images/confusion_matrix_and_roc_pr.png)

### Threshold Trade-Off & Lead Prioritization Lift
![Threshold Trade-Off and Lift Chart](images/threshold_tradeoff_and_lift.png)

### Feature Importance (Permutation AUC Drop) & Conversion Drivers
![Feature Importance and Intent Decile Drivers](images/feature_importance_and_drivers.png)

### Campaign Score Distribution & Priority Tiers (Full 63,856 Rows)
![Score Distribution and Priority Tiers](images/score_distribution_and_tiers.png)

---

## Live API Demo

Example real responses captured directly from `POST /predict` against the running FastAPI server:

```json
// Health check: GET /health
{
  "status": "ok",
  "model_loaded": true,
  "champion_model": "Logistic Regression (Balanced)",
  "decision_threshold": 0.4667,
  "metadata_loaded": true
}
```

```json
// Low-intent ICE lead (Generic, High Fatigue Risk, 55 days since engagement)
// POST /predict -> 200 OK
{
  "prediction": 0,
  "conversion_probability": 0.181139,
  "threshold_used": 0.4667,
  "priority_tier": "Low Priority",
  "model_name": "Logistic Regression (Balanced)",
  "derived_features": {
    "recent_engagement_flag": 0,
    "high_intent_flag": 0,
    "intent_engagement_score": 0.017857
  }
}
```

```json
// High-intent BEV EV Crossover lead (1:1 Next-Best-Offer, Low Exposure, 20 days)
// POST /predict -> 200 OK
{
  "prediction": 1,
  "conversion_probability": 0.676428,
  "threshold_used": 0.4667,
  "priority_tier": "High Priority",
  "model_name": "Logistic Regression (Balanced)",
  "derived_features": {
    "recent_engagement_flag": 1,
    "high_intent_flag": 1,
    "intent_engagement_score": 0.47619
  }
}
```

---

## My Individual Contribution

*(Note: No Git commit history is included in this repository folder, so this summary reflects the end-to-end engineering, ML, and analytical deliverables built in the project. If you collaborated with a team, keep the bullets matching the parts you personally owned and remove the rest.)*

| Area | Specific Contribution & Deliverable |
|---|---|
| **Problem Framing & EDA** | Audited all **63,856** rows (`2022-01` to `2025-12`), identified the **24.34%** class imbalance (**75.66%** majority-class accuracy baseline), verified zero missing/duplicate values, and uncovered real conversion drivers (`personalization_depth_band`, `ad_frequency_saturation_risk_band`, `shopper_intent_decile`, channel/segment mix). |
| **Root-Cause Diagnosis** | Diagnosed why the originally displayed "champion" reported **75.55% accuracy** with **2.09% recall**: UI/API hardcoded unbalanced Gradient Boosting, the notebook subsampled 5,000 rows and applied destructive IQR removal (dropping recent leads `< 22` days), and `app.py` introduced train/serve skew (`intent_engagement_score / 100` and hardcoded `"0"` flags). |
| **Feature Engineering & Parity** | Designed [features.py](features.py) as the single source of truth for schema, defaults, and derived features (`recent_engagement_flag`, `high_intent_flag`, `intent_engagement_score = intent / (days + 1)`, `activity_month_num`), ensuring identical logic during training and online scoring. |
| **Reproducible ML Pipeline & Validation** | Built [run_ml_pipeline.py](run_ml_pipeline.py) covering the full 63,856-row dataset with **5-fold stratified CV**, a **2025 temporal holdout check**, class-weighted comparison across 6 models (including Dummy & unbalanced baselines), leakage-free **out-of-fold F1 threshold tuning** (`0.4667`), **permutation feature importance** from the actual champion, and lift/threshold table exports. **Recall improved from 2.09% → 67.44%** (`ROC-AUC = 0.6425`, `PR-AUC = 0.3631`, top-decile **1.79× lift**). |
| **FastAPI Backend & Scoring API** | Engineered [app.py](app.py) to load `champion_model.pkl` + `model_metadata.json` dynamically, enforce Pydantic v2 input bounds, recompute derived features server-side, apply the OOF-tuned threshold and priority tiers (`Low` / `Medium` / `High`), and expose `/health`, `/predict`, `/api/analytics`, and `/api/metadata`. |
| **Interactive Frontend & Visuals** | Updated the dashboard (`index.html`), [static/model-analytics.js](static/model-analytics.js), and Jinja templates (`templates/pages/`) to render live metrics, comparison leaderboard, lift table, and threshold trade-off curve. Built [generate_visuals.py](generate_visuals.py) to generate all evaluation/EDA charts and captured live app screenshots. |
| **Testing & Documentation** | Created unit and API integration tests (`tests/test_ml_pipeline.py`, `tests/test_app.py` — **13/13 passing**), updated `test_predict.py`, pinned reproducible dependencies in `requirements.txt` (resolving Windows Application Control & Pydantic v2 compatibility), and authored [DOCUMENTATION.md](DOCUMENTATION.md) and this `README.md`. |

---

## Key Results Summary

On the full **63,856-row** dataset (**24.34%** positive rate; majority-class baseline accuracy **75.66%**):

| Model | Threshold | Accuracy | Bal. Acc | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced) [Selected]** | **0.4667** | 55.32% | 59.43% | 30.86% | **67.44%** | **0.4235** | **0.6425** | **0.3631** |
| Gradient Boosting (Balanced) | 0.4540 | 52.69% | 59.45% | 30.30% | 72.62% | 0.4276 | 0.6383 | 0.3582 |
| Gradient Boosting (Unbalanced Baseline) | 0.2178 | 54.19% | 59.41% | 30.60% | 69.59% | 0.4251 | 0.6360 | 0.3543 |
| Gradient Boosting (Unbalanced @ 0.50)* | 0.5000 | 75.77% | — | 70.97% | **0.71%** | **0.0140** | 0.6360 | 0.3543 |
| Dummy (Majority Class) | 0.5000 | 75.67% | 50.00% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.2433 |

\*Demonstrates the original failure mode: near-baseline accuracy with almost zero recall when unbalanced and evaluated at threshold `0.50`.

---

## Quick Start

From the `ML_automotive-main` directory (where `app.py` lives):

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv --system-site-packages .venv
.venv\Scripts\activate
pip install --upgrade -r requirements.txt

# 2. Train, cross-validate, tune threshold, and export all artifacts
python run_ml_pipeline.py

# 3. Regenerate evaluation & EDA charts in images/
python generate_visuals.py

# 4. Run the automated test suite (13 tests)
python -m unittest discover -s tests -v

# 5. Start the web application
python app.py
```

Open **http://127.0.0.1:8002** (Swagger docs at **http://127.0.0.1:8002/docs**).

> **Windows Application Control Note:** On machines where a policy blocks a newly downloaded `scikit-learn` DLL (e.g., `1.10.0` `_argkmin`), `requirements.txt` pins `scikit-learn==1.8.0` to match `champion_model.pkl`, and `--system-site-packages` lets `.venv` reuse the pre-approved `scikit-learn 1.8.0` while upgrading the web stack (`fastapi>=0.110`, `pydantic>=2.7`, `starlette>=0.37`, `uvicorn>=0.29`).

---

## Project Structure

- `features.py` — Shared schema and feature engineering (prevents train/serve skew)
- `run_ml_pipeline.py` — Reproducible training, 5-fold CV, temporal validation, OOF threshold tuning, permutation importance, and export
- `generate_visuals.py` — Generates all 5 publication-quality charts in `images/`
- `app.py` — FastAPI backend serving predictions, live analytics, health check, and HTML pages
- `index.html` — Main prediction & analytics dashboard
- `templates/pages/` & `static/` — Detail pages (`/model-analytics`, `/features`, `/insights`, `/audience`, `/conquest-targets`, `/guide`)
- `tests/test_ml_pipeline.py` & `tests/test_app.py` — Unit and API integration tests (`unittest`)
- `test_predict.py` — Optional manual smoke test against a running server
- `DOCUMENTATION.md` — Detailed technical report and methodology
- `model_metadata.json` — Exported evaluation summary, lift table, threshold curve, and dataset statistics
