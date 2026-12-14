"""Leakage-free feature engineering transformer for freight rate modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

EARTH_RADIUS_MILES = 3958.8

NUMERIC_MODEL_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "inv_distance",
    "log_distance",
    "haversine_miles",
    "circuity",
    "abs_dlat",
    "abs_dlon",
    "bearing_sin",
    "bearing_cos",
    "weight_clean",
    "log_weight",
    "weight_per_mile",
    "weight_was_missing",
    "weight_was_negative",
    "day_of_week",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

CATEGORICAL_MODEL_FEATURES = ["equipment"]


class FreightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive validated spatial, load-intensity, and temporal features."""

    def fit(self, X: pd.DataFrame, y=None) -> "FreightFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Spatial geometry features (generalize to unseen cities via coordinates)
        lat1 = np.radians(df["pickup_lat"].astype(float))
        lon1 = np.radians(df["pickup_lon"].astype(float))
        lat2 = np.radians(df["delivery_lat"].astype(float))
        lon2 = np.radians(df["delivery_lon"].astype(float))

        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        haversine = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.clip(np.sqrt(np.clip(a, 0.0, 1.0)), 0.0, 1.0))

        distance = df["distance"].astype(float).clip(lower=1.0)
        df["haversine_miles"] = haversine
        df["circuity"] = np.where(haversine > 1.0, distance / haversine, 1.0)
        df["inv_distance"] = 1.0 / distance
        df["log_distance"] = np.log1p(distance)
        df["abs_dlat"] = (df["delivery_lat"].astype(float) - df["pickup_lat"].astype(float)).abs()
        df["abs_dlon"] = (df["delivery_lon"].astype(float) - df["pickup_lon"].astype(float)).abs()

        y_bear = np.sin(dlon) * np.cos(lat2)
        x_bear = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
        bearing = np.arctan2(y_bear, x_bear)
        df["bearing_sin"] = np.sin(bearing)
        df["bearing_cos"] = np.cos(bearing)

        # Load weight features
        weight_clean = df["weight_clean"].astype(float).clip(lower=1.0)
        df["log_weight"] = np.log1p(weight_clean)
        df["weight_per_mile"] = weight_clean / distance

        # Calendar / day-of-week features (validated across all chronological folds)
        date_dt = pd.to_datetime(df["date_dt"])
        dow = date_dt.dt.dayofweek.astype(float)
        df["day_of_week"] = dow
        df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        df["is_weekend"] = (dow >= 5).astype(float)

        selected = df[NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES].copy()

        # Verify no infinite values in engineered numeric features
        num_vals = selected[NUMERIC_MODEL_FEATURES].to_numpy(dtype=float)
        if not np.isfinite(num_vals).all():
            raise ValueError("Non-finite values detected in engineered numeric features")

        return selected
