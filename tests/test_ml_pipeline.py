"""Unit tests for shared feature engineering, model artifacts, and selection logic.

Run with:
    python -m unittest tests/test_ml_pipeline.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import MODEL_FEATURES, engineer_features, prepare_inference_frame


class TestFeatureEngineering(unittest.TestCase):
    def test_engineer_features_from_activity_month(self):
        df = pd.DataFrame(
            [
                {
                    "activity_month": "2024-09",
                    "shopper_intent_decile": 9,
                    "days_since_last_brand_engagement": 20,
                },
                {
                    "activity_month": "2025-01",
                    "shopper_intent_decile": 3,
                    "days_since_last_brand_engagement": 45,
                },
            ]
        )
        out = engineer_features(df)
        self.assertEqual(out["activity_month_num"].tolist(), [9, 1])
        self.assertEqual(out["recent_engagement_flag"].tolist(), [1, 0])
        self.assertEqual(out["high_intent_flag"].tolist(), [1, 0])
        self.assertAlmostEqual(out["intent_engagement_score"].iloc[0], 9 / 21.0, places=6)
        self.assertAlmostEqual(out["intent_engagement_score"].iloc[1], 3 / 46.0, places=6)

    def test_prepare_inference_frame_overrides_stale_derived_values(self):
        frame = prepare_inference_frame(
            {
                "shopper_intent_decile": 10,
                "days_since_last_brand_engagement": 24,
                "recent_engagement_flag": "0",
                "high_intent_flag": "0",
                "intent_engagement_score": 99.0,
            }
        )
        self.assertEqual(list(frame.columns), MODEL_FEATURES)
        self.assertEqual(int(frame["recent_engagement_flag"].iloc[0]), 1)
        self.assertEqual(int(frame["high_intent_flag"].iloc[0]), 1)
        self.assertAlmostEqual(float(frame["intent_engagement_score"].iloc[0]), 10 / 25.0, places=6)


class TestModelArtifactsAndSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(ROOT / "champion_model.pkl")
        cls.metadata = json.loads((ROOT / "model_metadata.json").read_text(encoding="utf-8"))
        cls.results = pd.read_csv(ROOT / "model_results.csv")
        cls.importance = pd.read_csv(ROOT / "feature_importance.csv")
        cls.scores = pd.read_csv(ROOT / "lead_scores.csv")

    def test_required_artifacts_exist(self):
        for name in (
            "champion_model.pkl",
            "model_metadata.json",
            "model_results.csv",
            "feature_importance.csv",
            "lead_scores.csv",
        ):
            self.assertTrue((ROOT / name).exists(), f"Missing artifact: {name}")

    def test_selected_model_avoids_recall_collapse(self):
        selected = self.results[self.results["Selected"] == True]
        self.assertEqual(len(selected), 1, "Exactly one model must be selected.")
        champ = selected.iloc[0]
        dummy = self.results[self.results["Model"].str.contains("Dummy")].iloc[0]

        self.assertEqual(champ["Model"], self.metadata["champion_model"])
        self.assertGreaterEqual(float(champ["Recall"]), 0.50)
        self.assertGreater(float(champ["ROC-AUC"]), float(dummy["ROC-AUC"]))
        self.assertGreater(float(champ["PR-AUC"]), float(dummy["PR-AUC"]))
        self.assertGreater(float(champ["F1-Score"]), float(dummy["F1-Score"]))
        self.assertGreater(float(champ["Balanced Accuracy"]), float(dummy["Balanced Accuracy"]))

    def test_temporal_validation_and_lift_metadata(self):
        tv = self.metadata["temporal_validation"]
        self.assertGreater(tv["ROC-AUC"], 0.60)
        self.assertGreaterEqual(tv["Recall"], 0.50)
        lift = self.metadata["lift_table"]
        self.assertGreater(lift[0]["lift"], 1.5)

    def test_feature_importance_matches_model_features(self):
        self.assertEqual(set(self.importance["Feature"]), set(MODEL_FEATURES))

    def test_lead_scores_covers_full_dataset(self):
        self.assertEqual(len(self.scores), self.metadata["dataset"]["rows"])
        self.assertFalse(self.scores["milestone_score"].isna().any())
        self.assertTrue(
            set(self.scores["campaign_priority"].unique()).issubset(
                {"Low Priority", "Medium Priority", "High Priority"}
            )
        )

    def test_model_prediction_monotonicity_and_threshold(self):
        thr = float(self.metadata["decision_threshold"])
        low_df = prepare_inference_frame(
            {
                "vehicle_segment": "Compact SUV / Crossover",
                "shopper_intent_decile": 1,
                "powertrain_focus": "ICE",
                "days_since_last_brand_engagement": 55,
                "personalization_depth_band": "Generic",
                "ad_frequency_saturation_risk_band": "High Fatigue Risk",
            }
        )
        high_df = prepare_inference_frame(
            {
                "vehicle_segment": "EV Crossover",
                "shopper_intent_decile": 10,
                "powertrain_focus": "BEV",
                "days_since_last_brand_engagement": 20,
                "personalization_depth_band": "1:1 Next-Best-Offer",
                "ad_frequency_saturation_risk_band": "Low Exposure",
            }
        )
        low_p = float(self.model.predict_proba(low_df)[0][1])
        high_p = float(self.model.predict_proba(high_df)[0][1])
        self.assertGreater(high_p, low_p)
        self.assertLess(low_p, thr)
        self.assertGreaterEqual(high_p, thr)


if __name__ == "__main__":
    unittest.main()
