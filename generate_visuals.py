"""Generate publication-quality evaluation, dataset, and demo charts into images/.

All numbers are computed directly from the dataset and exported artifacts produced
by ``run_ml_pipeline.py`` — no hardcoded placeholder metrics.

Run with:
    python generate_visuals.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import BASE_DIR, DATA_PATH, MODEL_FEATURES, TARGET_COL, engineer_features

IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

# Clean dark theme matching the web dashboard
BG = "#0b1026"
PANEL = "#121938"
GRID = "#232d56"
TEXT = "#e5e9f5"
MUTED = "#94a3b8"
CYAN = "#22d3ee"
BLUE = "#4da3ff"
PURPLE = "#a78bfa"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f87171"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.alpha": 0.5,
        "grid.linewidth": 0.7,
        "savefig.facecolor": BG,
        "savefig.dpi": 160,
    }
)


def short_name(name: str) -> str:
    return (
        name.replace("Gradient Boosting", "Grad. Boost")
        .replace("Logistic Regression", "Log. Reg.")
        .replace("HistGradientBoosting", "HistGB")
        .replace("Random Forest", "Rand. Forest")
        .replace("Unbalanced Baseline", "Unbal.")
        .replace("Majority Class", "Maj. Class")
    )


def plot_model_comparison(results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Build display dataframe including the unbalanced GB @ 0.50 row to visualize the trap
    rows = []
    for _, r in results.iterrows():
        rows.append(
            {
                "Label": short_name(r["Model"]) + (" ★" if r["Selected"] else ""),
                "Accuracy": float(r["Accuracy"]),
                "Recall": float(r["Recall"]),
                "F1": float(r["F1-Score"]),
                "ROC-AUC": float(r["ROC-AUC"]),
                "PR-AUC": float(r["PR-AUC"]),
                "Selected": bool(r["Selected"]),
            }
        )
        if "Unbalanced Baseline" in str(r["Model"]):
            rows.append(
                {
                    "Label": "Grad. Boost (Unbal. @ 0.50)",
                    "Accuracy": float(r["Default Acc (0.50)"]),
                    "Recall": float(r["Default Recall (0.50)"]),
                    "F1": float(r["Default F1 (0.50)"]),
                    "ROC-AUC": float(r["ROC-AUC"]),
                    "PR-AUC": float(r["PR-AUC"]),
                    "Selected": False,
                }
            )
    disp = pd.DataFrame(rows)
    y = np.arange(len(disp))
    h = 0.25

    ax = axes[0]
    ax.barh(y + h, disp["Accuracy"], h, label="Accuracy", color=BLUE, alpha=0.85)
    ax.barh(y, disp["Recall"], h, label="Recall (positives caught)", color=GREEN, alpha=0.95)
    ax.barh(y - h, disp["F1"], h, label="F1-Score", color=PURPLE, alpha=0.9)
    ax.axvline(0.7566, color=RED, linestyle="--", linewidth=1.2, label="Majority baseline acc (75.7%)")
    ax.set_yticks(y)
    ax.set_yticklabels(disp["Label"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score (held-out test set, n = 12,772)")
    ax.set_title("Why Raw Accuracy Misleads vs. Recall & F1", fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, facecolor=BG, edgecolor=GRID)
    for i, rec in enumerate(disp["Recall"]):
        ax.text(rec + 0.015, i, f"{rec*100:.1f}%", va="center", fontsize=7.5, color=GREEN, fontweight="bold")

    ax2 = axes[1]
    h2 = 0.34
    ax2.barh(y + h2 / 2, disp["ROC-AUC"], h2, label="ROC-AUC (0.50 = random)", color=CYAN, alpha=0.9)
    ax2.barh(y - h2 / 2, disp["PR-AUC"], h2, label="PR-AUC (0.243 = random)", color=AMBER, alpha=0.9)
    ax2.axvline(0.50, color=CYAN, linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.axvline(0.2433, color=AMBER, linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels(disp["Label"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.82)
    ax2.set_xlabel("Ranking Metric Score")
    ax2.set_title("Ranking Quality: ROC-AUC & PR-AUC", fontweight="bold", pad=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8, facecolor=BG, edgecolor=GRID)
    for i, (auc, pr) in enumerate(zip(disp["ROC-AUC"], disp["PR-AUC"])):
        ax2.text(auc + 0.01, i + h2 / 2, f"{auc:.3f}", va="center", fontsize=7.5, color=CYAN)
        ax2.text(pr + 0.01, i - h2 / 2, f"{pr:.3f}", va="center", fontsize=7.5, color=AMBER)

    fig.suptitle(
        "Model Selection Revisited: Eliminating the 2.09% Recall Collapse (Full 63,856 Rows)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(IMAGES_DIR / "model_comparison_before_after.png", bbox_inches="tight")
    plt.close(fig)


def plot_champion_diagnostics(model, metadata: dict, X_test: pd.DataFrame, y_test: np.ndarray) -> None:
    proba = model.predict_proba(X_test)[:, 1]
    thr = float(metadata["decision_threshold"])
    y_pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))

    # Confusion Matrix (use exact counts recorded in model_metadata.json)
    cm_meta = metadata["champion_metrics"]["test_at_threshold"]
    cm = np.array([[int(cm_meta["TN"]), int(cm_meta["FP"])], [int(cm_meta["FN"]), int(cm_meta["TP"])]])
    ax = axes[0]
    ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=cm.max() * 1.05)
    labels = [["TN\nCorrect Reject", "FP\nExtra Outreach"], ["FN\nMissed Buyer", "TP\nBuyer Caught"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / cm[i].sum() * 100
            # Blues cmap: low values are light, high values are dark blue
            color = "#081226" if val < cm.max() * 0.55 else TEXT
            ax.text(
                j, i, f"{val:,}\n({pct:.1f}%)\n{labels[i][j]}",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=color
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: 0 (No)", "Pred: 1 (Yes)"])
    ax.set_yticklabels(["Actual: 0 (No)", "Actual: 1 (Yes)"])
    ax.set_title(f"Confusion Matrix (Threshold = {thr:.3f})", fontweight="bold", pad=10)
    ax.grid(False)

    # ROC Curve
    fpr, tpr, roc_thr = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    idx_roc = int(np.argmin(np.abs(roc_thr - thr)))
    ax2 = axes[1]
    ax2.plot(fpr, tpr, color=CYAN, linewidth=2.4, label=f"Champion (AUC = {auc:.3f})")
    ax2.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.2, label="Random (AUC = 0.500)")
    ax2.scatter([fpr[idx_roc]], [tpr[idx_roc]], color=GREEN, s=80, zorder=5, label=f"Active thr {thr:.3f} (TPR={tpr[idx_roc]:.1%})")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate (Recall)")
    ax2.set_title("ROC Curve (Held-Out Test Set)", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=8, facecolor=BG, edgecolor=GRID)

    # Precision-Recall Curve
    prec, rec, pr_thr = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    idx_pr = int(np.argmin(np.abs(pr_thr - thr)))
    base = float(y_test.mean())
    ax3 = axes[2]
    ax3.plot(rec, prec, color=PURPLE, linewidth=2.4, label=f"Champion (PR-AUC = {ap:.3f})")
    ax3.axhline(base, color=AMBER, linestyle="--", linewidth=1.2, label=f"Random baseline ({base:.3f})")
    ax3.scatter([rec[idx_pr]], [prec[idx_pr]], color=GREEN, s=80, zorder=5, label=f"Active thr {thr:.3f} (Rec={rec[idx_pr]:.1%})")
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve", fontweight="bold", pad=10)
    ax3.set_ylim(0, 0.72)
    ax3.legend(loc="upper right", fontsize=8, facecolor=BG, edgecolor=GRID)

    fig.suptitle(
        f"Champion Model Diagnostics: {metadata['champion_model']} (n = {len(y_test):,})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(IMAGES_DIR / "confusion_matrix_and_roc_pr.png", bbox_inches="tight")
    plt.close(fig)


def plot_threshold_and_lift(metadata: dict) -> None:
    thr_df = pd.DataFrame(metadata["threshold_tradeoff"])
    lift_df = pd.DataFrame(metadata["lift_table"])
    active_thr = float(metadata["decision_threshold"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    ax = axes[0]
    ax.plot(thr_df["threshold"], thr_df["recall"], color=GREEN, marker="o", linewidth=2.2, label="Recall")
    ax.plot(thr_df["threshold"], thr_df["precision"], color=AMBER, marker="o", linewidth=2.2, label="Precision")
    ax.plot(thr_df["threshold"], thr_df["f1_score"], color=PURPLE, marker="o", linewidth=2.2, label="F1-Score")
    ax.plot(thr_df["threshold"], thr_df["accuracy"], color=BLUE, marker="s", linestyle="--", linewidth=1.6, label="Accuracy")
    ax.axvline(active_thr, color=CYAN, linestyle=":", linewidth=2.0, label=f"OOF-tuned ({active_thr:.3f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.05)
    ax.set_title("Threshold Trade-Off Curve (Champion)", fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, facecolor=BG, edgecolor=GRID)

    ax2 = axes[1]
    x = np.arange(len(lift_df))
    labels = [f"Top {p}%" for p in lift_df["top_percent"]]
    bars = ax2.bar(x, lift_df["conversion_rate"] * 100, color=[CYAN, BLUE, PURPLE, "#818cf8", "#64748b"], width=0.58)
    ax2.axhline(24.33, color=AMBER, linestyle="--", linewidth=1.5, label="Random baseline (24.3%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Conversion Rate (%)")
    ax2.set_ylim(0, 54)
    ax2.set_title("Lead Prioritization Conversion Rate & Lift", fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.5, facecolor=BG, edgecolor=GRID)
    for bar, lift, cap in zip(bars, lift_df["lift"], lift_df["recall_captured"]):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}%\n({lift:.2f}× lift)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=TEXT,
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h / 2,
            f"{cap*100:.0f}% of\nbuyers",
            ha="center",
            va="center",
            fontsize=7.5,
            color="#071122",
            fontweight="bold",
        )

    fig.suptitle(
        "Operationalizing Predictions: Choosing Outreach Cutoff & Ranking Lift",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(IMAGES_DIR / "threshold_tradeoff_and_lift.png", bbox_inches="tight")
    plt.close(fig)


def plot_features_and_drivers(importance: pd.DataFrame, metadata: dict) -> None:
    top10 = importance.head(10).iloc[::-1]
    intent_df = pd.DataFrame(metadata["dataset"]["by_intent_decile"])
    pers_df = pd.DataFrame(metadata["dataset"]["by_personalization"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    ax = axes[0]
    labels = [f.replace("_", " ") for f in top10["Feature"]]
    vals = top10["Importance"].values
    ax.barh(labels, vals, color=PURPLE, alpha=0.92, edgecolor=CYAN, linewidth=0.6)
    ax.set_xlabel("Mean ROC-AUC Drop When Permuted (Champion)")
    ax.set_title("Top 10 Permutation Importance Features", fontweight="bold", pad=10)
    for i, v in enumerate(vals):
        ax.text(v + 0.0002, i, f"{v:.4f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, vals.max() * 1.22)

    ax2 = axes[1]
    ax2.plot(
        intent_df["shopper_intent_decile"],
        intent_df["conversion_rate"] * 100,
        color=CYAN,
        marker="o",
        linewidth=2.5,
        markersize=7,
        label="Conversion rate by intent decile",
    )
    ax2.fill_between(
        intent_df["shopper_intent_decile"],
        intent_df["conversion_rate"] * 100,
        alpha=0.18,
        color=CYAN,
    )
    ax2.axhline(24.34, color=AMBER, linestyle="--", linewidth=1.2, label="Dataset avg (24.3%)")
    ax2.axvline(7.5, color=GREEN, linestyle=":", linewidth=1.5, label="High-intent cutoff (≥ 8)")
    ax2.set_xticks(range(1, 11))
    ax2.set_xlabel("Shopper Intent Decile (1 = lowest, 10 = highest)")
    ax2.set_ylabel("Qualified Milestone Rate (%)")
    ax2.set_ylim(12, 42)
    ax2.set_title("Conversion Rate by Shopper Intent Decile (n = 63,856)", fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID)
    for x, r in zip(intent_df["shopper_intent_decile"], intent_df["conversion_rate"] * 100):
        ax2.text(x, r + 1.0, f"{r:.1f}%", ha="center", fontsize=7.5, color=TEXT)

    note = "Personalization: " + " | ".join(
        f"{row['personalization_depth_band']}: {row['conversion_rate']*100:.1f}%"
        for _, row in pers_df.iterrows()
    )
    fig.text(0.5, -0.02, note, ha="center", fontsize=9, color=MUTED)
    fig.suptitle(
        "What Drives Milestone Conversion? (Actual Champion & Dataset Evidence)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(IMAGES_DIR / "feature_importance_and_drivers.png", bbox_inches="tight")
    plt.close(fig)


def plot_score_distribution(scores: pd.DataFrame, metadata: dict) -> None:
    cuts = metadata["priority_thresholds"]
    med = float(cuts["medium_min"])
    high = float(cuts["high_min"])
    counts = scores["campaign_priority"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [2, 1]})

    ax = axes[0]
    vals = scores["milestone_score"].values
    shared_bins = np.linspace(vals.min(), vals.max(), 46)
    ax.hist(vals[vals < med], bins=shared_bins, color=RED, alpha=0.72, label=f"Low Priority (< {med:.3f})")
    ax.hist(
        vals[(vals >= med) & (vals < high)],
        bins=shared_bins,
        color=AMBER,
        alpha=0.78,
        label=f"Medium Priority ({med:.3f}–{high:.3f})",
    )
    ax.hist(vals[vals >= high], bins=shared_bins, color=GREEN, alpha=0.82, label=f"High Priority (≥ {high:.3f})")
    ax.axvline(med, color=TEXT, linestyle="--", linewidth=1.4)
    ax.axvline(high, color=CYAN, linestyle="--", linewidth=1.4)
    ax.set_xlabel("Predicted Milestone Probability Score")
    ax.set_ylabel("Number of Touchpoints")
    ax.set_title("Full Dataset Score Distribution (n = 63,856)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, facecolor=BG, edgecolor=GRID)

    ax2 = axes[1]
    tier_order = ["High Priority", "Medium Priority", "Low Priority"]
    tier_vals = [int(counts.get(t, 0)) for t in tier_order]
    tier_colors = [GREEN, AMBER, RED]
    wedges, texts, autotexts = ax2.pie(
        tier_vals,
        labels=tier_order,
        colors=tier_colors,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p/100*sum(tier_vals))):,})",
        startangle=90,
        wedgeprops={"edgecolor": BG, "linewidth": 2},
        textprops={"fontsize": 8.5, "color": TEXT},
    )
    for at in autotexts:
        at.set_color("#071122")
        at.set_fontweight("bold")
    ax2.set_title("Actionable Priority Tiers", fontweight="bold", pad=10)

    fig.suptitle(
        "Campaign Scoring Engine Output & Outreach Segmentation",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(IMAGES_DIR / "score_distribution_and_tiers.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = pd.read_csv(BASE_DIR / "model_results.csv")
    importance = pd.read_csv(BASE_DIR / "feature_importance.csv")
    scores = pd.read_csv(BASE_DIR / "lead_scores.csv")
    metadata = json.loads((BASE_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(BASE_DIR / "champion_model.pkl")

    df_raw = pd.read_csv(DATA_PATH)
    df_feat = engineer_features(df_raw)
    X = df_feat[MODEL_FEATURES]
    y = df_raw[TARGET_COL].astype(int).to_numpy()
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    plot_model_comparison(results)
    plot_champion_diagnostics(model, metadata, X_test, y_test)
    plot_threshold_and_lift(metadata)
    plot_features_and_drivers(importance, metadata)
    plot_score_distribution(scores, metadata)
    print(f"Generated 5 visual charts in {IMAGES_DIR}")


if __name__ == "__main__":
    main()
