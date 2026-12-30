function formatPercent(value) {
    if (value === undefined || value === null || Number.isNaN(Number(value))) return "--";
    return `${(Number(value) * 100).toFixed(1)}%`;
}

function formatScore(value, digits = 4) {
    if (value === undefined || value === null || Number.isNaN(Number(value))) return "--";
    return Number(value).toFixed(digits);
}

function isSelectedRow(model, championName) {
    if (model.Selected === true || String(model.Selected).toLowerCase() === "true") {
        return true;
    }
    return Boolean(championName) && model.Model === championName;
}

function selectChampion(models, championName) {
    if (!Array.isArray(models) || models.length === 0) {
        return null;
    }
    const flagged = models.find((m) => isSelectedRow(m, championName));
    if (flagged) return flagged;

    return [...models].sort((a, b) => Number(b["ROC-AUC"]) - Number(a["ROC-AUC"]))[0];
}

function setText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}

async function loadModelAnalyticsPage() {
    const status = document.getElementById("analytics-status");
    const tableBody = document.getElementById("analytics-table-body");
    const thresholdBody = document.getElementById("threshold-table-body");
    const liftBody = document.getElementById("lift-table-body");
    const featurePills = document.getElementById("top-feature-pills");

    try {
        const response = await fetch("/api/analytics");
        const data = await response.json();

        if (!response.ok || data.error || data.detail) {
            throw new Error(data.error || data.detail || "Unable to load analytics.");
        }

        const models = Array.isArray(data.model_results) ? data.model_results : [];
        const features = Array.isArray(data.top_features) ? data.top_features : [];
        const champion = selectChampion(models, data.champion_model);

        if (!champion) {
            tableBody.innerHTML = `<tr><td colspan="9"><div class="empty-state">No model comparison records were returned.</div></td></tr>`;
            setText("analytics-status", "No model rows available.");
            return;
        }

        setText("champion-model-name", champion.Model);
        setText(
            "champion-model-copy",
            `Selected by 5-fold CV ROC-AUC (${formatScore(champion["CV ROC-AUC"])}) and PR-AUC (${formatScore(champion["CV PR-AUC"])}) with OOF-tuned threshold ${formatScore(data.decision_threshold, 3)}.`
        );

        setText("champion-recall", formatPercent(champion.Recall));
        setText("champion-f1", formatScore(champion["F1-Score"], 3));
        setText("champion-roc-auc", formatScore(champion["ROC-AUC"], 3));
        setText("champion-pr-auc", formatScore(champion["PR-AUC"], 3));

        setText("cm-tp", champion.TP ?? "--");
        setText("cm-fn", champion.FN ?? "--");
        setText("cm-fp", champion.FP ?? "--");
        setText("cm-tn", champion.TN ?? "--");

        const tv = data.temporal_validation || {};
        if (tv.test_rows) {
            setText(
                "temporal-summary",
                `Trained on ${tv.train_period} (${Number(tv.train_rows).toLocaleString()} rows), tested on ${tv.test_period} (${Number(tv.test_rows).toLocaleString()} rows): ROC-AUC ${formatScore(tv["ROC-AUC"], 3)}, PR-AUC ${formatScore(tv["PR-AUC"], 3)}, Recall ${formatPercent(tv.Recall)}, F1 ${formatScore(tv["F1-Score"], 3)}.`
            );
        }

        setText("analytics-status", `Loaded ${models.length} models · ${Number(data.dataset?.rows || 0).toLocaleString()} rows`);

        tableBody.innerHTML = models.map((model) => {
            const isChamp = isSelectedRow(model, data.champion_model);
            const isDummy = String(model.Model).includes("Dummy");
            const isUnbalanced = String(model.Model).includes("Unbalanced");
            const badge = isChamp
                ? '<span class="chip success">Selected</span>'
                : isDummy
                    ? '<span class="chip">Baseline</span>'
                    : isUnbalanced
                        ? '<span class="chip warning">Unbalanced</span>'
                        : "";

            return `
                <tr class="${isChamp ? "highlight" : ""}">
                    <td>
                        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                            <strong>${model.Model}</strong>
                            ${badge}
                        </div>
                    </td>
                    <td>${formatScore(model.Threshold, 3)}</td>
                    <td>${formatPercent(model.Accuracy)}</td>
                    <td>${formatPercent(model["Balanced Accuracy"])}</td>
                    <td>${formatPercent(model.Precision)}</td>
                    <td><strong>${formatPercent(model.Recall)}</strong></td>
                    <td>${formatScore(model["F1-Score"], 3)}</td>
                    <td>${formatScore(model["ROC-AUC"], 3)}</td>
                    <td>${formatScore(model["PR-AUC"], 3)}</td>
                </tr>
            `;
        }).join("");

        const thresholdRows = Array.isArray(data.threshold_tradeoff) ? data.threshold_tradeoff : [];
        if (thresholdBody && thresholdRows.length > 0) {
            thresholdBody.innerHTML = thresholdRows.map((row) => {
                const isNear = Math.abs(Number(row.threshold) - Number(data.decision_threshold)) < 0.026;
                return `
                    <tr class="${isNear ? "highlight" : ""}">
                        <td>${formatScore(row.threshold, 2)}${isNear ? ' <span class="chip success">Near Selected</span>' : ""}</td>
                        <td>${formatPercent(row.accuracy)}</td>
                        <td>${formatPercent(row.balanced_accuracy)}</td>
                        <td>${formatPercent(row.precision)}</td>
                        <td><strong>${formatPercent(row.recall)}</strong></td>
                        <td>${formatScore(row.f1_score, 3)}</td>
                        <td>${formatPercent(row.flagged_rate)}</td>
                    </tr>
                `;
            }).join("");
        }

        const liftRows = Array.isArray(data.lift_table) ? data.lift_table : [];
        if (liftBody && liftRows.length > 0) {
            liftBody.innerHTML = liftRows.map((row) => `
                <tr>
                    <td><strong>Top ${row.top_percent}%</strong></td>
                    <td>${Number(row.leads_contacted).toLocaleString()}</td>
                    <td>${Number(row.positives_captured).toLocaleString()}</td>
                    <td>${formatPercent(row.conversion_rate)}</td>
                    <td>${formatPercent(row.recall_captured)}</td>
                    <td><strong>${Number(row.lift).toFixed(2)}×</strong></td>
                    <td>${formatScore(row.min_score, 3)}</td>
                </tr>
            `).join("");
        }

        if (featurePills) {
            featurePills.innerHTML = features.slice(0, 10).map((feature) => {
                const label = String(feature.Feature || "").replace(/_/g, " ");
                const imp = formatScore(feature.Importance, 4);
                return `<span class="pill">${label} (${imp})</span>`;
            }).join("");
        }
    } catch (error) {
        if (tableBody) {
            tableBody.innerHTML = `<tr><td colspan="9"><div class="empty-state">${error.message}</div></td></tr>`;
        }
        if (status) {
            status.textContent = "Analytics could not be loaded.";
        }
    }
}

if (document.readyState === "loading") {
    window.addEventListener("DOMContentLoaded", loadModelAnalyticsPage);
} else {
    loadModelAnalyticsPage();
}
