"""Manual smoke-test script for a running Automotive Lead Conversion server.

For full automated tests (no running server required), run:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8002")


def test_predict(label: str, data: dict) -> None:
    req = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"{label}: {resp.read().decode('utf-8')}")
    except urllib.error.URLError as exc:
        print(
            f"Could not reach {BASE_URL} ({exc}). "
            "Start the server first with 'python app.py', or run "
            "'python -m unittest discover -s tests -v' for offline tests."
        )
        sys.exit(1)


if __name__ == "__main__":
    test_predict(
        "Low Intent",
        {
            "vehicle_segment": "Compact SUV / Crossover",
            "shopper_intent_decile": 1,
            "powertrain_focus": "ICE",
            "days_since_last_brand_engagement": 55,
            "personalization_depth_band": "Generic",
            "ad_frequency_saturation_risk_band": "High Fatigue Risk",
        },
    )
    test_predict(
        "High Intent",
        {
            "vehicle_segment": "EV Crossover",
            "shopper_intent_decile": 10,
            "powertrain_focus": "BEV",
            "days_since_last_brand_engagement": 20,
            "personalization_depth_band": "1:1 Next-Best-Offer",
            "ad_frequency_saturation_risk_band": "Low Exposure",
        },
    )
