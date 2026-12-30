"""Integration tests for the FastAPI web application and API endpoints.

Requires the modern FastAPI / Pydantic v2 stack from ``requirements.txt``:
    pip install --upgrade -r requirements.txt

Run from the project directory with:
    python -m unittest tests/test_app.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from fastapi.testclient import TestClient

    import app as app_module
except Exception as exc:  # pragma: no cover - surfaces incompatible env clearly
    raise RuntimeError(
        "Failed to import FastAPI app. Install compatible dependencies with: "
        "pip install --upgrade -r requirements.txt"
    ) from exc


class TestFastAPIApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app_module.app)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["metadata_loaded"])
        self.assertIsNotNone(body["champion_model"])

    def test_analytics_and_metadata_match(self):
        analytics_resp = self.client.get("/api/analytics")
        meta_resp = self.client.get("/api/metadata")
        self.assertEqual(analytics_resp.status_code, 200)
        self.assertEqual(meta_resp.status_code, 200)

        analytics = analytics_resp.json()
        meta = meta_resp.json()
        self.assertEqual(analytics["champion_model"], meta["champion_model"])
        self.assertAlmostEqual(
            analytics["decision_threshold"], meta["decision_threshold"], places=4
        )
        self.assertGreaterEqual(len(analytics["model_results"]), 4)
        self.assertEqual(len(analytics["top_features"]), 10)
        self.assertGreater(len(analytics["lift_table"]), 0)
        self.assertGreater(len(analytics["threshold_tradeoff"]), 0)

    def test_predict_high_vs_low_intent(self):
        low_resp = self.client.post(
            "/predict",
            json={
                "vehicle_segment": "Compact SUV / Crossover",
                "shopper_intent_decile": 1,
                "powertrain_focus": "ICE",
                "days_since_last_brand_engagement": 55,
                "personalization_depth_band": "Generic",
                "ad_frequency_saturation_risk_band": "High Fatigue Risk",
            },
        )
        high_resp = self.client.post(
            "/predict",
            json={
                "vehicle_segment": "EV Crossover",
                "shopper_intent_decile": 10,
                "powertrain_focus": "BEV",
                "days_since_last_brand_engagement": 20,
                "personalization_depth_band": "1:1 Next-Best-Offer",
                "ad_frequency_saturation_risk_band": "Low Exposure",
            },
        )
        self.assertEqual(low_resp.status_code, 200)
        self.assertEqual(high_resp.status_code, 200)

        low = low_resp.json()
        high = high_resp.json()
        self.assertGreater(high["conversion_probability"], low["conversion_probability"])
        self.assertEqual(low["prediction"], 0)
        self.assertEqual(high["prediction"], 1)
        self.assertEqual(high["derived_features"]["high_intent_flag"], 1)
        self.assertEqual(high["derived_features"]["recent_engagement_flag"], 1)
        self.assertAlmostEqual(
            high["derived_features"]["intent_engagement_score"], 10 / 21.0, places=6
        )

    def test_predict_validates_bounds(self):
        bad_intent = self.client.post("/predict", json={"shopper_intent_decile": 15})
        self.assertEqual(bad_intent.status_code, 422)

        bad_days = self.client.post(
            "/predict", json={"days_since_last_brand_engagement": -5}
        )
        self.assertEqual(bad_days.status_code, 422)

    def test_all_html_routes_render(self):
        for route in (
            "/",
            "/model-analytics",
            "/features",
            "/insights",
            "/audience",
            "/conquest-targets",
            "/guide",
        ):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route failed: {route}")


if __name__ == "__main__":
    unittest.main()
