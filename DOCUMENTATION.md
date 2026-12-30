# Documentation: Automotive Lead Conversion Modeling, Validation & API

## 1. Root-Cause Diagnosis of the Original Issue

The originally displayed "Champion Model" reported **75.55% accuracy** and **2.09% recall** (missing ~98% of positive leads). Investigation uncovered five compounding defects:

1. **Majority-class accuracy trap**: Only **24.34%** of records achieve a milestone. Always predicting `0` gives **75.66%** accuracy, so 75.55% was actually *worse* than a trivial Dummy Classifier.
2. **UI vs. saved-model mismatch**: The original notebook actually saved `LogisticRegression(class_weight='balanced')` to `champion_model.pkl`, but `app.py`, `index.html`, `model-analytics.js`, and `PROJECT_SUMMARY.md` hardcoded **"Gradient Boosting"** as the champion and displayed Gradient Boosting's metrics (2.09% recall, 0.0395 F1 — even labeling it `"Good Balance"`).
3. **Unfair class balancing**: Logistic Regression and Random Forest were trained with `class_weight='balanced'`, while Gradient Boosting was left unbalanced at the default `0.50` probability cutoff.
4. **Subsampling & destructive IQR filtering**: The notebook subsampled only 5,000 of 63,856 rows (discarding 92% of the data) and applied IQR outlier removal to `days_since_last_brand_engagement`, removing valid recent leads (`< 22` days, which convert at **29.6%** vs the 24.3% baseline).
5. **Train/serve feature skew**:
   - `app.py` divided `intent_engagement_score` by `100.0` instead of computing `shopper_intent_decile / (days_since_last_brand_engagement + 1)`.
   - `app.py` and `index.html` passed hardcoded string `"0"` for `recent_engagement_flag` and `high_intent_flag`.
   - `index.html` omitted `Performance / Specialty` from the `vehicle_segment` dropdown.
   - `champion_model.pkl` had been serialized under `scikit-learn 1.7.2` while running under `1.8.0`.

---

## 2. Dataset Documentation

- **Source file**: `1778828549471_auto_marketing_01 1.csv`
- **Dimensions**: **63,856 rows × 24 columns** (0 missing values, 0 duplicate rows, 63,856 unique `campaign_touch_id` values)
- **Date span**: `2022-01` through `2025-12` (48 unique months)
- **Target column**: `qualified_marketing_milestone_achieved` (binary integer)
  - Class `0` (not achieved): **48,316** rows (**75.66%**)
  - Class `1` (achieved): **15,540** rows (**24.34%**)
  - Majority-class baseline accuracy: **75.66%**

### Feature Schema (25 Model Inputs)

Implemented once in `features.py` and shared by both training and serving:

- **Raw numeric (2)**:
  - `shopper_intent_decile` (1–10; decile 1: 17.27% conversion → decile 10: 35.18%, with a step-up at decile 8: 30.96%)
  - `days_since_last_brand_engagement` (range 15–67 days, mean 38.00, median 38.00)
- **Engineered numeric (4)**:
  - `recent_engagement_flag = 1 if days_since_last_brand_engagement <= 30 else 0`
  - `high_intent_flag = 1 if shopper_intent_decile >= 8 else 0`
  - `intent_engagement_score = shopper_intent_decile / (days_since_last_brand_engagement + 1.0)`
  - `activity_month_num` = calendar month integer `1–12` extracted from `activity_month`
- **Categorical (19, OneHotEncoded with `handle_unknown="ignore"`)**:
  - `vehicle_segment` (6 values), `model_year_position` (3), `powertrain_focus` (4), `primary_channel` (7), `secondary_channel_syndicated_flag` (2), `market_region_tier` (5), `nameplate_lifecycle_stage` (4), `incentive_program_pressure_band` (3), `competitive_conquest_intensity_band` (3), `days_supply_inventory_proxy_band` (3), `auto_loan_rate_environment_band` (3), `personalization_depth_band` (3), `dealer_cosponsored_local_campaign_flag` (2), `major_auto_show_or_event_window_flag` (2), `ev_adoption_maturity_region_band` (3), `ad_frequency_saturation_risk_band` (3), `certified_preowned_vs_new_intent_context` (3), `credit_availability_consumer_stress_band` (3), `multicultural_locale_creative_match_flag` (2).

### Measured Conversion Drivers (Full Dataset)

![Feature Importance and Intent Decile Drivers](images/feature_importance_and_drivers.png)

- **Personalization depth**: `1:1 Next-Best-Offer` **28.96%** vs `Segmented` 24.19% vs `Generic` **21.19%** (+7.77 pp)
- **Ad frequency fatigue**: `Typical` 25.29% / `Low Exposure` 25.21% vs `High Fatigue Risk` **19.44%** (-5.85 pp)
- **Primary channel**: `OEM Website / App` **26.91%**, `Paid Search` **26.86%**, `Programmatic Video / CTV` 23.74%, `Paid Social` 23.54%, `Dealer Co-op – Local Digital` 23.23%, `Email – CRM` 22.24%, `Auto Show / Experiential` **21.61%**
- **Vehicle segment**: `EV Crossover` **26.44%**, `Full-Size Pickup` 24.89%, `Performance / Specialty` 24.35%, `Midsize / 3-Row SUV` 23.74%, `Midsize Sedan` 23.59%, `Compact SUV / Crossover` 23.59%
- **Region mix (share / rate)**: `US – Major Metro` 34.05% (24.99%), `US – Suburban / Secondary` 32.06% (24.79%), `US – Rural / Exurban` 18.00% (22.39%), `Canada` 10.03% (24.86%), `Other Market` 5.86% (23.10%)
- **Multicultural creative match**: `Yes` **26.00%** vs `No` 23.14% (+2.86 pp)
- **Powertrain**: `BEV` **26.10%**, `PHEV` 25.01%, `Hybrid` 24.28%, `ICE` 23.38%

*(Note: Previous static HTML pages cited unsupported figures such as 58.4% Major Metro and "5-day engagement yields +38% lift"; the dataset minimum for `days_since_last_brand_engagement` is 15 days. Templates have been updated to match the actual CSV.)*

---

## 3. Training & Validation Methodology (`run_ml_pipeline.py`)

1. **No subsampling, no destructive outlier dropping**: Uses all **63,856** rows.
2. **Preprocessing inside `sklearn.pipeline.Pipeline`**: `StandardScaler` on the 6 numeric features and `OneHotEncoder(handle_unknown="ignore")` on the 19 categorical features — fitted exclusively inside each training fold to prevent leakage.
3. **Train / Test split**: Stratified **80/20** split (`random_state=42`)
   - Train: **51,084** rows (24.34% positive)
   - Held-out test: **12,772** rows (24.33% positive; 3,108 positives, 9,664 negatives)
4. **Stratified 5-Fold Cross-Validation** on the training set to estimate generalization stability (mean ± std ROC-AUC and PR-AUC).
5. **Leakage-free threshold tuning**: For each model, the F1-maximizing probability threshold is chosen strictly on **out-of-fold CV probabilities** from `X_train` — never on `X_test`.
6. **Selection criterion**: Highest 5-fold CV **ROC-AUC** among balanced candidate models (tie-broken by CV **PR-AUC**, then tuned **F1-Score**). Dummy and unbalanced models are included strictly as reference baselines.
7. **Temporal holdout check**: Retrains the selected champion architecture on **2022–2024** (52,371 rows) and evaluates on **2025** (11,485 rows) to confirm stability across time.
8. **Feature importance**: Computed via **permutation importance (ROC-AUC drop, 5 repeats)** on the held-out test set using the **actual selected champion model** (not a separate tree model).

---

## 4. Model Comparison & Validation Results

![Model Comparison Before and After](images/model_comparison_before_after.png)

### Cross-Validation & Held-Out Test Performance (n = 12,772)

| Model | CV ROC-AUC (± std) | CV PR-AUC | Test @ 0.50 Acc | Test @ 0.50 Recall | Test @ 0.50 F1 | OOF Thr | Test @ Thr Acc | Bal. Acc | Precision | Recall | F1-Score | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced) [Selected]** | **0.6371 ± 0.0071** | **0.3550** | 0.6079 | 0.5837 | 0.4201 | **0.4667** | 0.5532 | 0.5943 | 0.3086 | **0.6744** | **0.4235** | **0.6425** | **0.3631** |
| Gradient Boosting (Balanced) | 0.6341 ± 0.0075 | 0.3532 | 0.6130 | 0.5605 | 0.4134 | 0.4540 | 0.5269 | 0.5945 | 0.3030 | 0.7262 | 0.4276 | 0.6383 | 0.3582 |
| Gradient Boosting (Unbalanced Baseline) | 0.6325 ± 0.0079 | 0.3506 | **0.7577** | **0.0071** | **0.0140** | 0.2178 | 0.5419 | 0.5941 | 0.3060 | 0.6959 | 0.4251 | 0.6360 | 0.3543 |
| HistGradientBoosting (Balanced) | 0.6291 ± 0.0087 | 0.3474 | 0.6120 | 0.5698 | 0.4169 | 0.4325 | 0.4906 | 0.5826 | 0.2911 | 0.7619 | 0.4213 | 0.6331 | 0.3485 |
| Random Forest (Balanced) | 0.6284 ± 0.0059 | 0.3468 | 0.6505 | 0.4656 | 0.3933 | 0.4305 | 0.5142 | 0.5854 | 0.2962 | 0.7239 | 0.4204 | 0.6299 | 0.3480 |
| Dummy (Majority Class) | 0.5000 ± 0.0000 | 0.2434 | 0.7567 | 0.0000 | 0.0000 | 0.5000 | 0.7567 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2433 |

### Champion Diagnostics

![Champion Confusion Matrix, ROC, and PR Curves](images/confusion_matrix_and_roc_pr.png)

- **Why Accuracy failed**: Dummy gets **75.67%** accuracy with **0.00%** recall; unbalanced Gradient Boosting at `0.50` gets **75.77%** accuracy with **0.71%** recall (missing 99.3% of positives).
- **Balancing + threshold tuning solves recall collapse**: Switching to **`Logistic Regression (Balanced)`** at threshold **`0.4667`** raises recall from **2.09% → 67.44%** (**TP = 2,096**, **FN = 1,012**, **FP = 4,695**, **TN = 4,969**) and F1 from **0.0395 → 0.4235**.
- **Consistent across model families**: Linear, bagging, and boosting models all plateau near **0.63–0.64 ROC-AUC**, indicating moderate intrinsic signal in the features. A calibrated linear model is therefore the strongest, simplest, and most interpretable choice.
- **Temporal holdout (2025, n = 11,485, positive rate 24.65%)**: `ROC-AUC = 0.6408`, `PR-AUC = 0.3580`, `Balanced Accuracy = 0.6008`, `Recall = 0.6916`, `Precision = 0.3159`, `F1 = 0.4337` — virtually identical to random-split CV, confirming no temporal drift.

### Threshold Trade-Off & Top-K Prioritization Lift

![Threshold Trade-Off and Lift Chart](images/threshold_tradeoff_and_lift.png)

| Tier | Leads Contacted | Positives Captured | Conversion Rate | Total Recall Captured | Lift vs Random (24.3%) | Min Score |
|---|---:|---:|---:|---:|---:|---:|
| Top 10% | 1,277 | 557 | **43.62%** | 17.92% | **1.79×** | 0.6514 |
| Top 20% | 2,554 | 1,006 | **39.39%** | 32.37% | **1.62×** | 0.5943 |
| Top 30% | 3,832 | 1,384 | 36.12% | 44.53% | 1.48× | 0.5500 |
| Top 40% | 5,109 | 1,713 | 33.53% | 55.12% | 1.38× | 0.5108 |
| Top 50% | 6,386 | 2,015 | 31.55% | 64.83% | 1.30× | 0.4775 |

**Priority tiers used in production scoring:**

![Score Distribution and Priority Tiers](images/score_distribution_and_tiers.png)

- **High Priority**: score `≥ 0.595` (top 20% of scored touchpoints; 12,772 records)
- **Medium Priority**: score `0.4667 – 0.595` (above F1-optimal threshold; 21,380 records)
- **Low Priority**: score `< 0.4667` (29,704 records)

### Top 10 Permutation Importance Features (Champion ROC-AUC Drop)

1. `auto_loan_rate_environment_band` (0.0132)
2. `personalization_depth_band` (0.0126)
3. `shopper_intent_decile` (0.0099)
4. `ad_frequency_saturation_risk_band` (0.0090)
5. `days_supply_inventory_proxy_band` (0.0073)
6. `high_intent_flag` (0.0071)
7. `credit_availability_consumer_stress_band` (0.0051)
8. `multicultural_locale_creative_match_flag` (0.0045)
9. `dealer_cosponsored_local_campaign_flag` (0.0041)
10. `primary_channel` (0.0040)

---

## 5. Screenshots & Live API Demo

| Dashboard (`/`) | Model Analytics (`/model-analytics`) |
|---|---|
| ![Dashboard](images/app_dashboard.png) | ![Model Analytics](images/app_model_analytics.png) |

| Features Dictionary (`/features`) | Empirical Insights (`/insights`) |
|---|---|
| ![Features](images/app_features.png) | ![Insights](images/app_insights.png) |

### Verified `POST /predict` Responses

- **Low-intent ICE lead** (`decile=1`, `days=55`, `Generic`, `High Fatigue Risk`): `prediction=0`, `conversion_probability=0.181139`, `priority_tier="Low Priority"`, `derived_features={"recent_engagement_flag": 0, "high_intent_flag": 0, "intent_engagement_score": 0.017857}`
- **High-intent BEV EV Crossover lead** (`decile=10`, `days=20`, `1:1 Next-Best-Offer`, `Low Exposure`): `prediction=1`, `conversion_probability=0.676428`, `priority_tier="High Priority"`, `derived_features={"recent_engagement_flag": 1, "high_intent_flag": 1, "intent_engagement_score": 0.47619}`

---

## 6. Individual Contribution Summary

*(No Git commit log is present in this directory, so contributions are documented by deliverable area. Trim any items owned by teammates if presenting as a group project.)*

- **Data Audit & EDA**: Analyzed the full 63,856-row dataset across 48 months, quantified class imbalance (24.34% positive / 75.66% majority baseline), and replaced unsupported narrative statistics with verified dataset breakdowns.
- **Model Diagnostics & Re-Selection**: Diagnosed the 75.55% accuracy / 2.09% recall collapse, removed subsampling and destructive IQR truncation, introduced balanced training across candidate model families, and established CV-based selection with leakage-free OOF threshold tuning.
- **ML Pipeline & Shared Schema**: Implemented `features.py` (train/serve parity) and `run_ml_pipeline.py` (5-fold stratified CV, 2025 temporal holdout, permutation importance, lift/threshold exports).
- **Backend API & Interactive UI**: Refactored `app.py` (FastAPI + Pydantic v2 validation, `/health`, `/api/metadata`, dynamic `/api/analytics`, threshold-aware `/predict`) and updated `index.html`, `static/model-analytics.js`, and `templates/pages/*.html` so every metric and chart is live and accurate.
- **Visualizations, Testing & Documentation**: Built `generate_visuals.py` (5 diagnostic charts), captured live app screenshots, created `tests/test_ml_pipeline.py` and `tests/test_app.py` (**13/13 passing**), updated `requirements.txt` for reproducibility, and authored `DOCUMENTATION.md` and `README.md`.

---

## 7. Running & Testing the Application

```powershell
# Create a virtual environment (uses pre-approved sklearn 1.8.0 if WDAC blocks newer wheels)
python -m venv --system-site-packages .venv
.venv\Scripts\activate
pip install --upgrade -r requirements.txt

# Retrain & regenerate artifacts
python run_ml_pipeline.py

# Regenerate evaluation charts
python generate_visuals.py

# Run all 13 automated unit + API integration tests
python -m unittest discover -s tests -v

# Start the web server (default http://127.0.0.1:8002)
python app.py

# Optional: smoke-test a running server over HTTP
python test_predict.py
```

### API Endpoints

- `GET /health` — Server status, model loaded flag, champion name, active threshold
- `POST /predict` — Score a lead (recomputes derived features server-side; returns `prediction`, `conversion_probability`, `threshold_used`, `priority_tier`, `model_name`, `derived_features`)
- `GET /api/analytics` — Live model comparison, top 10 features, lift table, threshold curve, temporal validation, and dataset summary
- `GET /api/metadata` — Full exported `model_metadata.json`
- HTML pages: `/`, `/model-analytics`, `/features`, `/insights`, `/audience`, `/conquest-targets`, `/guide`

### Notebook Note

The notebook `Predictive_Marketing_Milestone_Attribution_Automotive_FINAL.ipynb` is retained for historical context; `run_ml_pipeline.py` is the canonical reproducible training script. Unused legacy static files (`pages/`, `templates/pages/settings.html`, `~WRL2462.tmp`, and dead modal code in `index.html`) have been removed.
