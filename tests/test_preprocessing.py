"""Tests for preprocessing and feature engineering transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import load_december_inputs, load_train_test
from src.feature_engineering import (
    CATEGORICAL_MODEL_FEATURES,
    NUMERIC_MODEL_FEATURES,
    FreightFeatureEngineer,
)
from src.preprocessing import CityCoordinateMapper, FreightDataCleaner


def test_negative_and_missing_weight_cleaning() -> None:
    sample = pd.DataFrame(
        {
            "pickup": ["Lexington", "Chicago"],
            "delivery": ["Fort Wayne", "Dallas"],
            "pickup_lat": [38.0, 41.8],
            "pickup_lon": [-84.5, -87.6],
            "delivery_lat": [41.1, 32.7],
            "delivery_lon": [-85.1, -96.8],
            "distance": [360.0, 920.0],
            "equipment": ["Dry Van", "Reefer"],
            "weight": [-32000.0, np.nan],
            "date": ["2025-05-01", "2025-05-02"],
        }
    )
    cleaner = FreightDataCleaner().fit(sample)
    cleaned = cleaner.transform(sample)
    assert cleaned.loc[0, "weight_clean"] == 32000.0
    assert cleaned.loc[0, "weight_was_negative"] == 1.0
    assert cleaned.loc[1, "weight_clean"] == 32000.0
    assert cleaned.loc[1, "weight_was_missing"] == 1.0


def test_city_coordinate_mapper_fills_december_coords() -> None:
    train_df = load_train_test().head(5000)
    dec_df = load_december_inputs()

    mapper = CityCoordinateMapper().fit(train_df)
    mapped_dec = mapper.transform(dec_df)

    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        assert col in mapped_dec.columns
        assert mapped_dec[col].notna().all()


def test_feature_engineering_produces_finite_values() -> None:
    train_df = load_train_test().head(200)
    mapper = CityCoordinateMapper().fit(train_df)
    cleaner = FreightDataCleaner().fit(train_df)
    engineer = FreightFeatureEngineer()

    transformed = engineer.transform(cleaner.transform(mapper.transform(train_df)))
    assert list(transformed.columns) == NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES
    assert np.isfinite(transformed[NUMERIC_MODEL_FEATURES].to_numpy(dtype=float)).all()
    assert (transformed["haversine_miles"] > 0).all()
    assert (transformed["circuity"] >= 0.99).all()
