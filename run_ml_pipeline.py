"""Reproducible training, cross-validation, threshold tuning, and export pipeline.

Addresses the original issues:
1. Trains on the full 63,856-row dataset (previously subsampled to 5,000 rows).
2. Removes IQR outlier filtering that previously dropped valid recently engaged leads.
3. Compares models fairly using Stratified 5-Fold CV + held-out test split +
   temporal holdout check (train 2022-2024, test 2025).
4. Tracks ranking & imbalance-aware metrics (ROC-AUC, PR-AUC / Average Precision,
   Balanced Accuracy, Recall, Precision, F1-Score, Brier Score, Top-K Lift)
   alongside Accuracy and a majority-class Dummy baseline.
5. Tunes the decision threshold on out-of-fold validation probabilities ONLY
   (never on the test set) to avoid the 2.09% recall collapse at threshold 0.50.
6. Computes permutation feature importance from the actual selected champion model
   and exports all artifacts consistently for the FastAPI app.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from features import (
    BASE_DIR,
    CATEGORICAL_FEATURES,
    DATA_FILENAME,
    DATA_PATH,
    DATE_COL,
    ID_COL,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    engineer_features,
    load_dataset,
)

MODEL_PATH = BASE_DIR / "champion_model.pkl"
RESULTS_PATH = BASE_DIR / "model_results.csv"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"
METADATA_PATH = BASE_DIR / "model_metadata.json"
LEAD_SCORES_PATH = BASE_DIR / "lead_scores.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def build_preprocessor(dense_output: bool = False) -> ColumnTransformer:
    """Create the feature preprocessor with StandardScaler + OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_candidate_specs() -> List[Dict[str, Any]]:
    """Return candidate model configurations for fair comparison."""
    return [
        {
            "name": "Dummy (Majority Class)",
            "estimator": lambda: DummyClassifier(strategy="most_frequent"),
            "dense": False,
            "use_sample_weight": False,
            "selectable": False,
        },
        {
            "name": "Logistic Regression (Balanced)",
            "estimator": lambda: LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "dense": False,
            "use_sample_weight": False,
            "selectable": True,
        },
        {
            "name": "Random Forest (Balanced)",
            "estimator": lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "dense": False,
            "use_sample_weight": False,
            "selectable": True,
        },
        {
            "name": "Gradient Boosting (Unbalanced Baseline)",
            "estimator": lambda: GradientBoostingClassifier(
                n_estimators=80,
                learning_rate=0.08,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
            "dense": False,
            "use_sample_weight": False,
            "selectable": False,  # kept specifically to document the 0.50 recall issue
        },
        {
            "name": "Gradient Boosting (Balanced)",
            "estimator": lambda: GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.06,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
            "dense": False,
            "use_sample_weight": True,
            "selectable": True,
        },
        {
            "name": "HistGradientBoosting (Balanced)",
            "estimator": lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "dense": True,
            "use_sample_weight": False,
            "selectable": True,
        },
    ]


def fit_pipeline(
    spec: Dict[str, Any], X: pd.DataFrame, y: pd.Series
) -> Pipeline:
    """Build and fit a preprocessing + classifier pipeline."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(dense_output=spec["dense"])),
            ("classifier", spec["estimator"]()),
        ]
    )
    if spec["use_sample_weight"]:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y)
        pipeline.fit(X, y, classifier__sample_weight=sample_weight)
    else:
        pipeline.fit(X, y)
    return pipeline


def find_best_f1_threshold(
    y_true: np.ndarray, y_proba: np.ndarray
) -> Tuple[float, float]:
    """Find the probability threshold maximizing F1-score on validation predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5, float(f1_score(y_true, (y_proba >= 0.5).astype(int), zero_division=0))

    denom = precisions[:-1] + recalls[:-1]
    f1s = np.divide(
        2 * precisions[:-1] * recalls[:-1],
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def compute_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute comprehensive binary classification metrics at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc_auc = float(roc_auc_score(y_true, y_proba))
    pr_auc = float(average_precision_score(y_true, y_proba))
    return {
        "Threshold": round(float(threshold), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced Accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(pr_auc, 4),
        "Brier Score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def compute_lift_table(y_true: np.ndarray, y_proba: np.ndarray) -> List[Dict[str, float]]:
    """Compute cumulative capture rate and lift across top deciles/tiers."""
    base_rate = float(np.mean(y_true))
    order = np.argsort(y_proba)[::-1]
    y_sorted = np.asarray(y_true)[order]
    n = len(y_sorted)
    total_pos = max(int(y_sorted.sum()), 1)

    rows = []
    for pct in (10, 20, 30, 40, 50):
        k = max(1, int(round(n * (pct / 100.0))))
        top_pos = int(y_sorted[:k].sum())
        conv_rate = top_pos / k
        capture_rate = top_pos / total_pos
        lift = conv_rate / base_rate if base_rate > 0 else 0.0
        rows.append(
            {
                "top_percent": pct,
                "leads_contacted": k,
                "positives_captured": top_pos,
                "conversion_rate": round(conv_rate, 4),
                "recall_captured": round(capture_rate, 4),
                "lift": round(lift, 2),
                "min_score": round(float(y_proba[order[k - 1]]), 4),
            }
        )
    return rows


def compute_dataset_summary(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Generate factual dataset statistics directly from the CSV."""
    y = df_raw[TARGET_COL]
    pos_count = int(y.sum())
    neg_count = int(len(y) - pos_count)
    pos_rate = float(y.mean())

    region_stats = (
        df_raw.groupby("market_region_tier")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("count", ascending=False)
    )
    segment_stats = (
        df_raw.groupby("vehicle_segment")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    channel_stats = (
        df_raw.groupby("primary_channel")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    powertrain_stats = (
        df_raw.groupby("powertrain_focus")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    personalization_stats = (
        df_raw.groupby("personalization_depth_band")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    fatigue_stats = (
        df_raw.groupby("ad_frequency_saturation_risk_band")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    intent_stats = (
        df_raw.groupby("shopper_intent_decile")[TARGET_COL]
        .agg(["count", "mean"])
        .sort_index()
    )
    valid_categories = {
        col: sorted(df_raw[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    def _to_records(frame: pd.DataFrame, key_name: str, include_share: bool = False):
        total = len(df_raw)
        records = []
        for idx, row in frame.iterrows():
            item: Dict[str, Any] = {
                key_name: str(idx),
                "count": int(row["count"]),
                "conversion_rate": round(float(row["mean"]), 4),
            }
            if include_share:
                item["share"] = round(float(row["count"]) / total, 4)
            records.append(item)
        return records

    return {
        "source_file": DATA_FILENAME,
        "rows": int(len(df_raw)),
        "columns": int(df_raw.shape[1]),
        "missing_values": int(df_raw.isna().sum().sum()),
        "duplicate_rows": int(df_raw.duplicated().sum()),
        "unique_ids": int(df_raw[ID_COL].nunique()),
        "date_min": str(df_raw[DATE_COL].min()),
        "date_max": str(df_raw[DATE_COL].max()),
        "unique_months": int(df_raw[DATE_COL].nunique()),
        "target_col": TARGET_COL,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_rate": round(pos_rate, 4),
        "majority_baseline_accuracy": round(1.0 - pos_rate, 4),
        "days_since_engagement_min": int(df_raw["days_since_last_brand_engagement"].min()),
        "days_since_engagement_max": int(df_raw["days_since_last_brand_engagement"].max()),
        "days_since_engagement_mean": round(float(df_raw["days_since_last_brand_engagement"].mean()), 2),
        "days_since_engagement_median": round(float(df_raw["days_since_last_brand_engagement"].median()), 2),
        "by_region": _to_records(region_stats, "market_region_tier", include_share=True),
        "by_segment": _to_records(segment_stats, "vehicle_segment", include_share=True),
        "by_channel": _to_records(channel_stats, "primary_channel", include_share=True),
        "by_powertrain": _to_records(powertrain_stats, "powertrain_focus", include_share=True),
        "by_personalization": _to_records(personalization_stats, "personalization_depth_band"),
        "by_fatigue": _to_records(fatigue_stats, "ad_frequency_saturation_risk_band"),
        "by_intent_decile": [
            {
                "shopper_intent_decile": int(idx),
                "count": int(row["count"]),
                "conversion_rate": round(float(row["mean"]), 4),
            }
            for idx, row in intent_stats.iterrows()
        ],
        "valid_categories": valid_categories,
    }


def main() -> None:
    print("=" * 80)
    print("AUTOMOTIVE LEAD CONVERSION — FULL REPRODUCIBLE ML PIPELINE")
    print("=" * 80)

    df_raw = load_dataset(DATA_PATH)
    print(f"Loaded dataset: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    print(
        f"Target positive rate: {df_raw[TARGET_COL].mean() * 100:.2f}% "
        f"(majority-class baseline accuracy: {(1 - df_raw[TARGET_COL].mean()) * 100:.2f}%)"
    )

    dataset_summary = compute_dataset_summary(df_raw)

    df_feat = engineer_features(df_raw)
    X = df_feat[MODEL_FEATURES]
    y = df_raw[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(
        f"Stratified split: train={len(X_train):,} ({y_train.mean()*100:.2f}% pos), "
        f"test={len(X_test):,} ({y_test.mean()*100:.2f}% pos)"
    )

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    results_rows: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_probas: Dict[str, np.ndarray] = {}
    cv_summary: Dict[str, Dict[str, float]] = {}

    for spec in get_candidate_specs():
        name = spec["name"]
        print(f"\n--- Evaluating: {name} ---")

        oof_proba = np.zeros(len(X_train), dtype=float)
        fold_roc: List[float] = []
        fold_pr: List[float] = []

        for train_idx, val_idx in skf.split(X_train, y_train_arr):
            fold_pipe = fit_pipeline(
                spec, X_train.iloc[train_idx], y_train.iloc[train_idx]
            )
            val_proba = fold_pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            oof_proba[val_idx] = val_proba
            fold_roc.append(float(roc_auc_score(y_train_arr[val_idx], val_proba)))
            fold_pr.append(float(average_precision_score(y_train_arr[val_idx], val_proba)))

        oof_threshold, oof_best_f1 = find_best_f1_threshold(y_train_arr, oof_proba)
        if name == "Dummy (Majority Class)":
            oof_threshold = 0.5

        cv_metrics = {
            "cv_roc_auc_mean": round(float(np.mean(fold_roc)), 4),
            "cv_roc_auc_std": round(float(np.std(fold_roc)), 4),
            "cv_pr_auc_mean": round(float(np.mean(fold_pr)), 4),
            "cv_pr_auc_std": round(float(np.std(fold_pr)), 4),
            "oof_threshold": round(oof_threshold, 4),
            "oof_f1_at_threshold": round(oof_best_f1, 4),
        }
        cv_summary[name] = cv_metrics

        pipeline = fit_pipeline(spec, X_train, y_train)
        fitted_pipelines[name] = pipeline

        proba_test = pipeline.predict_proba(X_test)[:, 1]
        test_probas[name] = proba_test

        default_metrics = compute_metrics(y_test_arr, proba_test, threshold=0.50)
        tuned_metrics = compute_metrics(y_test_arr, proba_test, threshold=oof_threshold)

        # Primary row uses the OOF-tuned threshold (avoids recall collapse while
        # preventing leakage because the threshold was chosen strictly on CV OOF).
        row = {
            "Model": name,
            "Selected": False,
            "Selectable": spec["selectable"],
            "CV ROC-AUC": cv_metrics["cv_roc_auc_mean"],
            "CV ROC-AUC Std": cv_metrics["cv_roc_auc_std"],
            "CV PR-AUC": cv_metrics["cv_pr_auc_mean"],
            "CV PR-AUC Std": cv_metrics["cv_pr_auc_std"],
            "Default Acc (0.50)": default_metrics["Accuracy"],
            "Default Recall (0.50)": default_metrics["Recall"],
            "Default F1 (0.50)": default_metrics["F1-Score"],
            **tuned_metrics,
        }
        results_rows.append(row)

        print(
            f"  CV ROC-AUC: {cv_metrics['cv_roc_auc_mean']:.4f} +/- {cv_metrics['cv_roc_auc_std']:.4f} | "
            f"CV PR-AUC: {cv_metrics['cv_pr_auc_mean']:.4f}"
        )
        print(
            f"  Test @ 0.50 -> Acc={default_metrics['Accuracy']:.4f}, "
            f"Prec={default_metrics['Precision']:.4f}, "
            f"Rec={default_metrics['Recall']:.4f}, "
            f"F1={default_metrics['F1-Score']:.4f}"
        )
        print(
            f"  Test @ {oof_threshold:.3f} (OOF-tuned) -> Acc={tuned_metrics['Accuracy']:.4f}, "
            f"BalAcc={tuned_metrics['Balanced Accuracy']:.4f}, "
            f"Prec={tuned_metrics['Precision']:.4f}, "
            f"Rec={tuned_metrics['Recall']:.4f}, "
            f"F1={tuned_metrics['F1-Score']:.4f}, "
            f"ROC-AUC={tuned_metrics['ROC-AUC']:.4f}, "
            f"PR-AUC={tuned_metrics['PR-AUC']:.4f}"
        )

    results_df = pd.DataFrame(results_rows)

    # Select champion strictly among selectable (balanced) models by CV ROC-AUC,
    # breaking ties by CV PR-AUC, then tuned F1-Score.
    selectable_df = results_df[results_df["Selectable"]].sort_values(
        by=["CV ROC-AUC", "CV PR-AUC", "F1-Score"], ascending=False
    )
    champion_name = str(selectable_df.iloc[0]["Model"])
    champion_spec = next(
        s for s in get_candidate_specs() if s["name"] == champion_name
    )
    champion_pipeline = fitted_pipelines[champion_name]
    champion_threshold = float(cv_summary[champion_name]["oof_threshold"])
    champion_test_proba = test_probas[champion_name]

    results_df.loc[results_df["Model"] == champion_name, "Selected"] = True
    results_df = results_df.drop(columns=["Selectable"]).sort_values(
        by=["Selected", "CV ROC-AUC", "CV PR-AUC"], ascending=[False, False, False]
    )

    champion_row = results_df[results_df["Model"] == champion_name].iloc[0].to_dict()
    champion_default = compute_metrics(y_test_arr, champion_test_proba, threshold=0.50)

    print("\n" + "=" * 80)
    print(f"SELECTED CHAMPION: {champion_name}")
    print(
        f"  CV ROC-AUC={champion_row['CV ROC-AUC']:.4f} | "
        f"Test ROC-AUC={champion_row['ROC-AUC']:.4f} | "
        f"Test PR-AUC={champion_row['PR-AUC']:.4f}"
    )
    print(
        f"  OOF Threshold={champion_threshold:.4f} -> "
        f"Recall={champion_row['Recall']:.4f}, "
        f"Precision={champion_row['Precision']:.4f}, "
        f"F1={champion_row['F1-Score']:.4f}, "
        f"BalAcc={champion_row['Balanced Accuracy']:.4f}, "
        f"Accuracy={champion_row['Accuracy']:.4f}"
    )
    print("=" * 80)

    # Temporal validation check (train on 2022-2024, evaluate on 2025)
    year = df_raw[DATE_COL].str[:4].astype(int)
    temp_train_mask = year <= 2024
    temp_test_mask = year == 2025
    temp_pipe = fit_pipeline(
        champion_spec, X.loc[temp_train_mask], y.loc[temp_train_mask]
    )
    temp_proba = temp_pipe.predict_proba(X.loc[temp_test_mask])[:, 1]
    temporal_metrics = compute_metrics(
        y.loc[temp_test_mask].to_numpy(), temp_proba, threshold=champion_threshold
    )
    temporal_validation = {
        "train_period": "2022-01 to 2024-12",
        "test_period": "2025-01 to 2025-12",
        "train_rows": int(temp_train_mask.sum()),
        "test_rows": int(temp_test_mask.sum()),
        "test_positive_rate": round(float(y.loc[temp_test_mask].mean()), 4),
        **temporal_metrics,
    }
    print(
        f"Temporal holdout (2025, n={temporal_validation['test_rows']:,}): "
        f"ROC-AUC={temporal_metrics['ROC-AUC']:.4f}, "
        f"PR-AUC={temporal_metrics['PR-AUC']:.4f}, "
        f"Recall={temporal_metrics['Recall']:.4f}, "
        f"F1={temporal_metrics['F1-Score']:.4f}"
    )

    # Permutation feature importance on the held-out test set using the ACTUAL champion
    print("\nComputing permutation feature importance on held-out test set...")
    perm = permutation_importance(
        champion_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "Feature": MODEL_FEATURES,
                "Importance": np.maximum(perm.importances_mean, 0.0),
                "Importance_Mean_Raw": perm.importances_mean,
                "Importance_Std": perm.importances_std,
            }
        )
        .sort_values(by="Importance_Mean_Raw", ascending=False)
        .reset_index(drop=True)
    )

    # Score full dataset using the champion model + OOF threshold
    all_scores = champion_pipeline.predict_proba(X)[:, 1]
    all_preds = (all_scores >= champion_threshold).astype(int)
    high_cut = float(np.quantile(all_scores, 0.80))
    medium_cut = float(champion_threshold)
    if high_cut <= medium_cut:
        high_cut = min(0.95, medium_cut + 0.10)

    def _assign_priority(score: float) -> str:
        if score >= high_cut:
            return "High Priority"
        if score >= medium_cut:
            return "Medium Priority"
        return "Low Priority"

    lead_scores_df = pd.DataFrame(
        {
            ID_COL: df_raw[ID_COL],
            "milestone_score": np.round(all_scores, 6),
            "predicted_milestone": all_preds,
            "campaign_priority": [_assign_priority(s) for s in all_scores],
        }
    )

    # Lift table on held-out test set
    lift_table = compute_lift_table(y_test_arr, champion_test_proba)

    # Threshold trade-off curve for UI / documentation
    threshold_grid = []
    for thr in np.linspace(0.25, 0.75, 11):
        m = compute_metrics(y_test_arr, champion_test_proba, threshold=float(thr))
        threshold_grid.append(
            {
                "threshold": round(float(thr), 2),
                "accuracy": m["Accuracy"],
                "balanced_accuracy": m["Balanced Accuracy"],
                "precision": m["Precision"],
                "recall": m["Recall"],
                "f1_score": m["F1-Score"],
                "flagged_rate": round((m["TP"] + m["FP"]) / len(y_test_arr), 4),
            }
        )

    # Persist artifacts
    joblib.dump(champion_pipeline, MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)
    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    lead_scores_df.to_csv(LEAD_SCORES_PATH, index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "champion_model": champion_name,
        "selection_criterion": (
            "Highest 5-fold stratified CV ROC-AUC among balanced models "
            "(tie-broken by CV PR-AUC and OOF-tuned F1-score); decision threshold "
            "selected strictly on out-of-fold CV probabilities to maximize F1-score."
        ),
        "decision_threshold": round(champion_threshold, 4),
        "priority_thresholds": {
            "medium_min": round(medium_cut, 4),
            "high_min": round(high_cut, 4),
        },
        "champion_metrics": {
            "cv": cv_summary[champion_name],
            "test_at_threshold": {
                k: v
                for k, v in champion_row.items()
                if k
                in {
                    "Threshold",
                    "Accuracy",
                    "Balanced Accuracy",
                    "Precision",
                    "Recall",
                    "F1-Score",
                    "ROC-AUC",
                    "PR-AUC",
                    "Brier Score",
                    "TP",
                    "FP",
                    "TN",
                    "FN",
                }
            },
            "test_at_default_050": champion_default,
        },
        "temporal_validation": temporal_validation,
        "lift_table": lift_table,
        "threshold_tradeoff": threshold_grid,
        "score_distribution": {
            "mean": round(float(all_scores.mean()), 4),
            "median": round(float(np.median(all_scores)), 4),
            "min": round(float(all_scores.min()), 4),
            "max": round(float(all_scores.max()), 4),
            "priority_counts": {
                str(k): int(v)
                for k, v in lead_scores_df["campaign_priority"].value_counts().items()
            },
        },
        "dataset": dataset_summary,
        "model_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cv_summary": cv_summary,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nArtifacts exported:")
    print(f"  - {MODEL_PATH.name}")
    print(f"  - {RESULTS_PATH.name}")
    print(f"  - {FEATURE_IMPORTANCE_PATH.name}")
    print(f"  - {METADATA_PATH.name}")
    print(f"  - {LEAD_SCORES_PATH.name} ({len(lead_scores_df):,} rows)")


if __name__ == "__main__":
    main()
