# Project Summary

**Goal**: Predict automotive qualified marketing milestones (`qualified_marketing_milestone_achieved`) reliably under class imbalance and serve predictions + live analytics through a reproducible, well-tested FastAPI web app.

**Key Fixes**:
- **Model selection & evaluation**: Replaced the misleading hardcoded `"Gradient Boosting"` champion label (75.55% accuracy vs 75.66% majority baseline, 2.09% recall, 0.0395 F1) with **`Logistic Regression (Balanced)`** selected via 5-fold stratified CV ROC-AUC (`0.6371 ± 0.0071`) and PR-AUC (`0.3550`), evaluated with an OOF-tuned decision threshold (`0.4667`). Recall increased from **2.09% → 67.44%** on the held-out test set (2,096 of 3,108 positives captured).
- **Full dataset & clean validation**: Trains on all **63,856** rows (no 5,000-row subsampling, no IQR truncation of valid recent leads) with both 5-fold stratified CV and a **2025 temporal holdout** check (`ROC-AUC = 0.6408`, `Recall = 69.16%`).
- **Train/serve parity**: Extracted `features.py` so `intent_engagement_score = intent / (days + 1)`, `recent_engagement_flag`, and `high_intent_flag` are computed identically during training and online inference.
- **Honest UI & tests**: Updated the dashboard and analytics pages to load live metadata, confusion counts, lift table, and threshold curves from `/api/analytics`, and added `tests/test_app.py`.

See [DOCUMENTATION.md](DOCUMENTATION.md) for complete documentation and [README.md](README.md) for run/test instructions.
