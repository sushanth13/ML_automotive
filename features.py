"""Shared schema and feature engineering for training and serving.

Keeping feature derivation in one module prevents train/serve skew between
``run_ml_pipeline.py`` and the FastAPI application in ``app.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "1778828549471_auto_marketing_01 1.csv"
DATA_PATH = BASE_DIR / DATA_FILENAME

ID_COL = "campaign_touch_id"
DATE_COL = "activity_month"
TARGET_COL = "qualified_marketing_milestone_achieved"

RAW_NUMERIC_FEATURES: List[str] = [
    "shopper_intent_decile",
    "days_since_last_brand_engagement",
]

ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "recent_engagement_flag",
    "high_intent_flag",
    "intent_engagement_score",
    "activity_month_num",
]

NUMERIC_FEATURES: List[str] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES: List[str] = [
    "vehicle_segment",
    "model_year_position",
    "powertrain_focus",
    "primary_channel",
    "secondary_channel_syndicated_flag",
    "market_region_tier",
    "nameplate_lifecycle_stage",
    "incentive_program_pressure_band",
    "competitive_conquest_intensity_band",
    "days_supply_inventory_proxy_band",
    "auto_loan_rate_environment_band",
    "personalization_depth_band",
    "dealer_cosponsored_local_campaign_flag",
    "major_auto_show_or_event_window_flag",
    "ev_adoption_maturity_region_band",
    "ad_frequency_saturation_risk_band",
    "certified_preowned_vs_new_intent_context",
    "credit_availability_consumer_stress_band",
    "multicultural_locale_creative_match_flag",
]

MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DEFAULT_LEAD_VALUES: Dict[str, object] = {
    "vehicle_segment": "Compact SUV / Crossover",
    "model_year_position": "Current Model Year",
    "powertrain_focus": "ICE",
    "primary_channel": "Paid Social",
    "secondary_channel_syndicated_flag": "No",
    "shopper_intent_decile": 6,
    "market_region_tier": "US – Major Metro",
    "nameplate_lifecycle_stage": "Steady State",
    "incentive_program_pressure_band": "Moderate APR / Cash",
    "competitive_conquest_intensity_band": "Moderate",
    "days_supply_inventory_proxy_band": "Balanced",
    "auto_loan_rate_environment_band": "Adverse – Rising APR",
    "personalization_depth_band": "Segmented",
    "dealer_cosponsored_local_campaign_flag": "No",
    "days_since_last_brand_engagement": 38,
    "major_auto_show_or_event_window_flag": "No",
    "ev_adoption_maturity_region_band": "Growing",
    "ad_frequency_saturation_risk_band": "Typical",
    "certified_preowned_vs_new_intent_context": "New Vehicle Focus",
    "credit_availability_consumer_stress_band": "Benign",
    "multicultural_locale_creative_match_flag": "No",
    "activity_month_num": 6,
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with all model features derived consistently.

    Expects ``shopper_intent_decile`` and ``days_since_last_brand_engagement``
    plus either ``activity_month`` (``YYYY-MM`` string) or ``activity_month_num``.
    Always recomputes ``recent_engagement_flag``, ``high_intent_flag``, and
    ``intent_engagement_score`` from the raw inputs to guarantee parity between
    training and online inference.
    """
    out = df.copy()

    intent = pd.to_numeric(out["shopper_intent_decile"], errors="raise").astype(float)
    days = pd.to_numeric(out["days_since_last_brand_engagement"], errors="raise").astype(float)

    out["shopper_intent_decile"] = intent
    out["days_since_last_brand_engagement"] = days
    out["recent_engagement_flag"] = (days <= 30).astype(int)
    out["high_intent_flag"] = (intent >= 8).astype(int)
    out["intent_engagement_score"] = intent / (days + 1.0)

    if DATE_COL in out.columns:
        parsed = pd.to_datetime(out[DATE_COL], format="%Y-%m", errors="coerce")
        if parsed.isna().any():
            parsed = pd.to_datetime(out[DATE_COL], errors="coerce")
        out["activity_month_num"] = parsed.dt.month.astype(int)
    elif "activity_month_num" in out.columns:
        out["activity_month_num"] = pd.to_numeric(
            out["activity_month_num"], errors="raise"
        ).astype(int)
    else:
        raise ValueError(
            f"Input must contain either '{DATE_COL}' or 'activity_month_num'."
        )

    return out


def prepare_inference_frame(payload: Dict[str, object]) -> pd.DataFrame:
    """Build a single-row DataFrame ordered identically to training features."""
    row = dict(DEFAULT_LEAD_VALUES)
    for key, value in payload.items():
        if value is not None:
            row[key] = value
    df = pd.DataFrame([row])
    df = engineer_features(df)
    return df[MODEL_FEATURES]


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw automotive marketing dataset CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Expected '{DATA_FILENAME}' in {BASE_DIR}."
        )
    return pd.read_csv(path)
