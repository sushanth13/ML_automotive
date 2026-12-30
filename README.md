# Automotive Lead Conversion & Milestone Attribution Platform

A reproducible machine learning pipeline and FastAPI web application that predicts whether an automotive marketing touchpoint will achieve a qualified marketing milestone (`qualified_marketing_milestone_achieved`), prioritizes leads into actionable outreach tiers, and surfaces live model diagnostics.

> For deeper technical notes and API schema details, see **[DOCUMENTATION.md](DOCUMENTATION.md)**.

## Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results & Evaluation](#results--evaluation)
- [Screenshots & Visualizations](#screenshots--visualizations)
- [Live API Demo](#live-api-demo)
- [How to Reproduce](#how-to-reproduce)
- [Project Structure](#project-structure)
- [Individual Contribution](#individual-contribution)

---

## Problem Statement

Automotive marketing teams touch tens of thousands of prospects across paid search, social, OEM web/app, email, video, and dealer co-op campaigns. Because sales and CRM follow-up capacity is finite, teams need a reliable way to **rank and prioritize touchpoints most likely to convert into a qualified marketing milestone** without missing genuine buyers.

### Why the Original Model Failed
Only **24.34%** of touchpoints convert (class `1`), while **75.66%** do not (class `0`). This creates a classic **class-imbalance accuracy trap**:

1. **Misleading accuracy:** A trivial Dummy Classifier that *always* predicts `0` gets **75.66%** accuracy with **0.00% recall**. The originally displayed model reported **75.55% accuracy** and only **2.09% recall** — missing nearly **98% of positive buyers**.
2. **UI vs. saved-model mismatch:** The original notebook actually serialized `LogisticRegression(class_weight="balanced")`, while the FastAPI app and frontend hardcoded **Gradient Boosting** (unbalanced at threshold `0.50`) as the champion.
3. **Training flaws:** The original notebook subsampled only 5,000 of 63,856 rows (discarding 92% of the data) and applied IQR filtering to `days_since_last_brand_engagement`, removing valid recent leads (`< 22` days, which convert at **29.6%**).
4. **Train/serve skew:** `app.py` divided `intent_engagement_score` by `100` instead of computing `shopper_intent_decile / (days_since_last_brand_engagement + 1)`, and hardcoded `recent_engagement_flag` / `high_intent_flag` to `"0"`.

**Goal:** Rebuild model selection, evaluation, serving, and documentation around **imbalance-aware metrics** (`ROC-AUC`, `PR-AUC`, `Recall`, `F1-Score`, `Balanced Accuracy`, and `Top-K Lift`) with full train/serve parity and reproducible tests.

---

## Dataset

- **File:** `1778828549471_auto_marketing_01 1.csv`
- **Size:** **63,856 rows × 24 columns**
- **Data quality:** `0` missing values, `0` duplicate rows, `63,856` unique `campaign_touch_id` records
- **Time span:** `2022-01` to `2025-12` (48 months)
- **Target variable:** `qualified_marketing_milestone_achieved` (binary)
  - Class `0` (not achieved): **48,316** rows (**75.66%**)
  - Class `1` (achieved): **15,540** rows (**24.34%**)
  - Majority-class baseline accuracy: **75.66%**

### Feature Groups (25 Model Inputs)
| Group | Count | Columns |
|---|---:|---|
| **Raw numeric** | 2 | `shopper_intent_decile` (1–10), `days_since_last_brand_engagement` (15–67 days; mean `38.0`) |
| **Engineered numeric** | 4 | `recent_engagement_flag` (`days <= 30`), `high_intent_flag` (`intent >= 8`), `intent_engagement_score` (`intent / (days + 1)`), `activity_month_num` (`1–12` from `activity_month`) |
| **Categorical (One-Hot Encoded)** | 19 | `vehicle_segment` (6), `model_year_position` (3), `powertrain_focus` (4), `primary_channel` (7), `secondary_channel_syndicated_flag` (2), `market_region_tier` (5), `nameplate_lifecycle_stage` (4), `incentive_program_pressure_band` (3), `competitive_conquest_intensity_band` (3), `days_supply_inventory_proxy_band` (3), `auto_loan_rate_environment_band` (3), `personalization_depth_band` (3), `dealer_cosponsored_local_campaign_flag` (2), `major_auto_show_or_event_window_flag` (2), `ev_adoption_maturity_region_band` (3), `ad_frequency_saturation_risk_band` (3), `certified_preowned_vs_new_intent_context` (3), `credit_availability_consumer_stress_band` (3), `multicultural_locale_creative_match_flag` (2) |

### Key Empirical Conversion Patterns
- **Shopper intent decile:** `10` converts at **35.18%** vs. `1` at **17.27%** (sharp step-up at decile `8`: **30.96%**).
- **Personalization depth:** `1:1 Next-Best-Offer` **28.96%** vs. `Segmented` **24.19%** vs. `Generic` **21.19%** (+7.77 pp).
- **Ad frequency saturation:** `High Fatigue Risk` drops conversion to **19.44%** vs. `Typical` **25.29%** / `Low Exposure` **25.21%**.
- **Primary channel:** `OEM Website / App` (**26.91%**) and `Paid Search` (**26.86%**) outperform `Auto Show / Experiential` (**21.61%**).
- **Vehicle segment & powertrain:** `EV Crossover` (**26.44%**) and `BEV` (**26.10%**) lead over `Compact SUV / Crossover` (**23.59%**) and `ICE` (**23.38%**).
- **Region share:** `US – Major Metro` **34.05%** (24.99% conv.), `US – Suburban / Secondary` **32.06%** (24.79%), `US – Rural / Exurban` **18.00%** (22.39%), `Canada` **10.03%** (24.86%), `Other Market` **5.86%** (23.10%).

---

## Methodology

The canonical training and validation workflow lives in [run_ml_pipeline.py](run_ml_pipeline.py) and imports shared feature logic from [features.py](features.py):

1. **Full-data training & zero destructive filtering:** All **63,856** rows are retained (no 5,000-row subsampling, no IQR truncation of valid recent leads).
2. **Train/serve parity:** `features.engineer_features()` computes every engineered numeric feature identically in training (`run_ml_pipeline.py`) and online inference (`app.py`).
3. **Leak-free preprocessing pipeline:** `StandardScaler` (numeric) and `OneHotEncoder(handle_unknown="ignore")` (categorical) sit inside a scikit-learn `Pipeline`, fitted strictly within each training split/fold.
4. **Data splitting & validation:**
   - Stratified **80/20** holdout split (`random_state=42`): **51,084** train / **12,772** test (`3,108` positives, `9,664` negatives).
   - **Stratified 5-Fold Cross-Validation** on the training set (mean ± std `ROC-AUC` and `PR-AUC`).
   - **Temporal holdout check:** retrain champion on **2022–2024** (`52,371` rows), evaluate on **2025** (`11,485` rows) to verify stability over time.
5. **Fair model comparison:** Evaluates 6 models including a majority-class `Dummy` baseline, an unbalanced `Gradient Boosting` baseline (to reproduce the `0.50` recall collapse), and 4 class-balanced classifiers (`Logistic Regression`, `Gradient Boosting`, `HistGradientBoosting`, `Random Forest`).
6. **Leakage-free threshold tuning:** For each model, the F1-maximizing probability cutoff is selected strictly on **out-of-fold CV probabilities** from `X_train` — never on `X_test`.
7. **Selection criterion:** Highest 5-fold CV `ROC-AUC` among balanced models (tie-broken by CV `PR-AUC`, then tuned `F1-Score`).
8. **Model-agnostic interpretability:** Permutation feature importance (`ROC-AUC` drop, 5 repeats) computed on the held-out test set using the **actual selected champion model**.
9. **Production artifact export:** Saves `champion_model.pkl`, `model_results.csv`, `feature_importance.csv`, `lead_scores.csv` (all 63,856 rows), and `model_metadata.json`, which `app.py` and the frontend consume dynamically.

---

## Results & Evaluation

### Cross-Validation & Held-Out Test Comparison (`n = 12,772`)

| Model | CV ROC-AUC (± std) | CV PR-AUC | Threshold | Accuracy | Bal. Acc | Precision | **Recall** | **F1-Score** | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced) [Selected]** | **0.6371 ± 0.0071** | **0.3550** | **0.4667** | 55.32% | 59.43% | 30.86% | **67.44%** | **0.4235** | **0.6425** | **0.3631** |
| Gradient Boosting (Balanced) | 0.6341 ± 0.0075 | 0.3532 | 0.4540 | 52.69% | 59.45% | 30.30% | 72.62% | 0.4276 | 0.6383 | 0.3582 |
| Gradient Boosting (Unbalanced Baseline) | 0.6325 ± 0.0079 | 0.3506 | 0.2178 | 54.19% | 59.41% | 30.60% | 69.59% | 0.4251 | 0.6360 | 0.3543 |
| Gradient Boosting (Unbalanced @ 0.50)\* | 0.6325 ± 0.0079 | 0.3506 | 0.5000 | **75.77%** | — | 70.97% | **0.71%** | **0.0140** | 0.6360 | 0.3543 |
| HistGradientBoosting (Balanced) | 0.6291 ± 0.0087 | 0.3474 | 0.4325 | 49.06% | 58.26% | 29.11% | 76.19% | 0.4213 | 0.6331 | 0.3485 |
| Random Forest (Balanced) | 0.6284 ± 0.0059 | 0.3468 | 0.4305 | 51.42% | 58.54% | 29.62% | 72.39% | 0.4204 | 0.6299 | 0.3480 |
| Dummy (Majority Class) | 0.5000 ± 0.0000 | 0.2434 | 0.5000 | 75.67% | 50.00% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.2433 |

\*Included specifically to show the original failure mode: near-baseline accuracy with almost zero recall when unbalanced and evaluated at `0.50`.

### Key Highlights
- **Recall recovery:** **2.09% → 67.44%** (**TP = 2,096**, **FN = 1,012**, **FP = 4,695**, **TN = 4,969** on the held-out test set); `F1-Score` improved **0.0395 → 0.4235**.
- **Temporal stability (2025 holdout, `n = 11,485`, 24.65% positive):** `ROC-AUC = 0.6408`, `PR-AUC = 0.3580`, `Balanced Accuracy = 0.6008`, `Recall = 0.6916`, `Precision = 0.3159`, `F1 = 0.4337` — virtually identical to random-split CV.
- **Model ceiling & responsible use:** Linear, bagging, and boosting families all plateau around `0.63–0.64` `ROC-AUC`, reflecting moderate intrinsic signal in the features. The score should therefore be used for **ranked outreach prioritization**, not automated lead rejection.

### Top-K Lead Prioritization Lift (Test Set)
| Segment | Leads Contacted | Positives Captured | Conversion Rate | Total Buyers Captured | Lift vs. Random (24.3%) | Min Score |
|---|---:|---:|---:|---:|---:|---:|
| **Top 10%** | 1,277 | 557 | **43.62%** | 17.92% | **1.79×** | 0.6514 |
| **Top 20%** | 2,554 | 1,006 | **39.39%** | 32.37% | **1.62×** | 0.5943 |
| **Top 30%** | 3,832 | 1,384 | 36.12% | 44.53% | 1.48× | 0.5500 |
| **Top 40%** | 5,109 | 1,713 | 33.53% | 55.12% | 1.38× | 0.5108 |
| **Top 50%** | 6,386 | 2,015 | 31.55% | 64.83% | 1.30× | 0.4775 |

**Priority tiers assigned by the API:** `High Priority` (`≥ 0.595`, top 20%), `Medium Priority` (`0.4667 – 0.595`), `Low Priority` (`< 0.4667`).

**Top 5 permutation importance features (`ROC-AUC` drop):** `auto_loan_rate_environment_band` (`0.0132`), `personalization_depth_band` (`0.0126`), `shopper_intent_decile` (`0.0099`), `ad_frequency_saturation_risk_band` (`0.0090`), `days_supply_inventory_proxy_band` (`0.0073`).

---

## Screenshots & Visualizations

### Live Application Screenshots

| Main Dashboard (`/`) | Model Analytics Leaderboard (`/model-analytics`) |
|---|---|
| ![Automotive Lead Conversion Dashboard](images/app_dashboard.png) | ![Model Comparative Analytics Leaderboard](images/app_model_analytics.png) |

| Feature Schema Reference (`/features`) | Empirical Insights (`/insights`) |
|---|---|
| ![Feature Schema Reference Page](images/app_features.png) | ![Empirical Conversion Insights Page](images/app_insights.png) |

### Evaluation & Diagnostic Charts

![Model Comparison Before and After](images/model_comparison_before_after.png)
![Champion Confusion Matrix, ROC, and PR Curves](images/confusion_matrix_and_roc_pr.png)
![Threshold Trade-Off and Lift Chart](images/threshold_tradeoff_and_lift.png)
![Feature Importance and Intent Decile Drivers](images/feature_importance_and_drivers.png)
![Score Distribution and Priority Tiers](images/score_distribution_and_tiers.png)

---

## Live API Demo

Captured directly from the running FastAPI server (`http://127.0.0.1:8002`):

```json
// GET /health -> 200 OK
{
  "status": "ok",
  "model_loaded": true,
  "champion_model": "Logistic Regression (Balanced)",
  "decision_threshold": 0.4667,
  "metadata_loaded": true
}
```

```json
// Low-intent ICE lead (decile=1, days=55, Generic, High Fatigue Risk)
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
// High-intent BEV EV Crossover lead (decile=10, days=20, 1:1 Next-Best-Offer, Low Exposure)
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

## How to Reproduce

### Prerequisites
- Python **3.10+** (verified on Python 3.14)
- `git`

### Step-by-Step Setup & Reproduction

```powershell
# 1. Clone the repository
git clone https://github.com/sushanth13/ML_automotive.git
cd ML_automotive

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install --upgrade -r requirements.txt

# 3. Retrain, cross-validate, tune threshold, and regenerate all ML artifacts
python run_ml_pipeline.py

# 4. Regenerate evaluation & diagnostic charts in images/
python generate_visuals.py

# 5. Run the full automated test suite (13 unit + API integration tests)
python -m unittest discover -s tests -v

# 6. Start the FastAPI web application
python app.py
```

Open:
- **Dashboard:** http://127.0.0.1:8002
- **Model Analytics:** http://127.0.0.1:8002/model-analytics
- **Interactive Swagger API Docs:** http://127.0.0.1:8002/docs
- **Health Check:** http://127.0.0.1:8002/health

Optional smoke test against the running server:
```powershell
python test_predict.py
```

Override host/port/reload via environment variables:
```powershell
$env:HOST="127.0.0.1"; $env:PORT="8000"; $env:RELOAD="false"; python app.py
```

> **Windows Application Control Note:** If Windows Application Control blocks a newly downloaded `scikit-learn` DLL (e.g., `1.10.0` `_argkmin`), `requirements.txt` pins `scikit-learn==1.8.0` to match `champion_model.pkl`. You can create the venv with `python -m venv --system-site-packages .venv` and reuse a pre-approved `scikit-learn 1.8.0` while upgrading the web stack (`fastapi>=0.110`, `pydantic>=2.7`, `starlette>=0.37`, `uvicorn>=0.29`).

### API Endpoints
| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status, model loaded flag, champion name, active threshold |
| `POST` | `/predict` | Score a lead; recomputes derived features server-side and returns probability, decision, tier, and derived values |
| `GET` | `/api/analytics` | Live model comparison, top 10 features, lift table, threshold trade-off, temporal validation, dataset summary |
| `GET` | `/api/metadata` | Full exported `model_metadata.json` |
| `GET` | `/`, `/model-analytics`, `/features`, `/insights`, `/audience`, `/conquest-targets`, `/guide` | Dashboard and detail pages |

---

## Project Structure

```text
ML_automotive/
├── 1778828549471_auto_marketing_01 1.csv  # Raw dataset (63,856 × 24)
├── features.py                            # Shared schema & feature engineering (train/serve parity)
├── run_ml_pipeline.py                     # Reproducible training, CV, temporal check & export
├── generate_visuals.py                    # Generates evaluation & EDA charts into images/
├── app.py                                 # FastAPI server & scoring API
├── index.html                             # Main prediction & analytics dashboard
├── templates/                             # Jinja base & detail page templates
├── static/                                # CSS & frontend analytics scripts
├── tests/
│   ├── test_ml_pipeline.py                # Unit tests for features, artifacts & selection rules
│   └── test_app.py                        # FastAPI integration tests
├── test_predict.py                        # Optional HTTP smoke test for a running server
├── images/                                # Live app screenshots & diagnostic charts
├── champion_model.pkl                     # Exported champion sklearn Pipeline (1.8.0)
├── model_results.csv                      # Full CV & test metrics across all 6 models
├── feature_importance.csv                 # Champion permutation importance (25 features)
├── model_metadata.json                    # Threshold, lift, temporal & dataset metadata
├── lead_scores.csv                        # Full 63,856-row scored touchpoints
├── requirements.txt                       # Pinned runtime & test dependencies
├── DOCUMENTATION.md                       # Extended technical report
├── PROJECT_SUMMARY.md                     # Concise executive summary
└── README.md                              # Project overview & reproduction guide
```

---

## Individual Contribution

*(Update or trim bullets below to reflect exact ownership if presenting as part of a team.)*

| Area | Specific Contribution & Deliverable |
|---|---|
| **Problem Framing & EDA** | Audited all **63,856** rows (`2022-01` to `2025-12`), identified the **24.34%** class imbalance (**75.66%** majority baseline), verified data cleanliness, and quantified true conversion drivers across intent, personalization, fatigue, channel, segment, and region. |
| **Root-Cause Diagnosis** | Diagnosed the **75.55% accuracy / 2.09% recall** failure: hardcoded unbalanced Gradient Boosting in UI/API, 5,000-row subsampling, destructive IQR filtering (`< 22` days), and train/serve skew (`intent_engagement_score / 100`, hardcoded `"0"` flags). |
| **Shared Feature Pipeline** | Implemented [features.py](features.py) as the single source of truth for schema, defaults, and engineered features shared across training and inference. |
| **ML Pipeline & Validation** | Built [run_ml_pipeline.py](run_ml_pipeline.py) with full-dataset training, 5-fold stratified CV, 2025 temporal holdout, fair class-balanced comparison across 6 models, leakage-free OOF threshold tuning (`0.4667`), permutation importance, and lift/threshold exports — raising recall from **2.09% → 67.44%**. |
| **Backend API & Interactive UI** | Refactored [app.py](app.py) (Pydantic v2 validation, dynamic metadata, `/health`, `/api/metadata`, threshold-aware `/predict`) and updated `index.html`, `static/model-analytics.js`, and `templates/pages/*` to display live, verified metrics. |
| **Visuals, Tests & Repo Hygiene** | Built [generate_visuals.py](generate_visuals.py), captured 4 live app screenshots, added `tests/test_ml_pipeline.py` & `tests/test_app.py` (**13/13 passing**), removed legacy dead files, pinned `requirements.txt`, merged PR #1 cleanly into `main`, and authored `README.md` & `DOCUMENTATION.md`. |
