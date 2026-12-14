"""Leakage-free data cleaning and preprocessing transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


class CityCoordinateMapper(BaseEstimator, TransformerMixin):
    """Learn city -> (lat, lon) mapping from training data and fill missing coords."""

    def fit(self, X: pd.DataFrame, y=None) -> "CityCoordinateMapper":
        city_coords: dict[str, tuple[float, float]] = {}

        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(X.columns):
            p_df = X[["pickup", "pickup_lat", "pickup_lon"]].dropna()
            for city, grp in p_df.groupby("pickup"):
                city_coords[str(city)] = (
                    float(grp["pickup_lat"].median()),
                    float(grp["pickup_lon"].median()),
                )

        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(X.columns):
            d_df = X[["delivery", "delivery_lat", "delivery_lon"]].dropna()
            for city, grp in d_df.groupby("delivery"):
                city_coords.setdefault(
                    str(city),
                    (
                        float(grp["delivery_lat"].median()),
                        float(grp["delivery_lon"].median()),
                    ),
                )

        self.city_coords_ = city_coords
        self.fallback_lat_ = float(X["pickup_lat"].median()) if "pickup_lat" in X.columns else 36.0
        self.fallback_lon_ = float(X["pickup_lon"].median()) if "pickup_lon" in X.columns else -90.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for prefix in ["pickup", "delivery"]:
            lat_col = f"{prefix}_lat"
            lon_col = f"{prefix}_lon"
            city_col = prefix

            if lat_col not in df.columns:
                df[lat_col] = np.nan
            if lon_col not in df.columns:
                df[lon_col] = np.nan

            df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
            df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

            missing_mask = df[lat_col].isna() | df[lon_col].isna()
            if missing_mask.any() and city_col in df.columns:
                mapped_lats = df.loc[missing_mask, city_col].map(
                    lambda c: self.city_coords_.get(str(c), (self.fallback_lat_, self.fallback_lon_))[0]
                )
                mapped_lons = df.loc[missing_mask, city_col].map(
                    lambda c: self.city_coords_.get(str(c), (self.fallback_lat_, self.fallback_lon_))[1]
                )
                df.loc[missing_mask, lat_col] = df.loc[missing_mask, lat_col].fillna(mapped_lats)
                df.loc[missing_mask, lon_col] = df.loc[missing_mask, lon_col].fillna(mapped_lons)

        return df


class FreightDataCleaner(BaseEstimator, TransformerMixin):
    """Clean weight sign anomalies, coerce numeric/date types, and standardize schema."""

    def __init__(self, max_valid_weight: float = 80_000.0) -> None:
        self.max_valid_weight = max_valid_weight

    def fit(self, X: pd.DataFrame, y=None) -> "FreightDataCleaner":
        df = X.copy()
        w = pd.to_numeric(df["weight"], errors="coerce").abs()
        w = w.where((w > 0) & (w <= self.max_valid_weight), np.nan)
        self.weight_median_ = float(w.median()) if not w.isna().all() else 31_000.0
        self.distance_median_ = float(pd.to_numeric(df["distance"], errors="coerce").median())
        self.equipment_mode_ = (
            str(df["equipment"].dropna().mode().iloc[0])
            if "equipment" in df.columns and not df["equipment"].dropna().empty
            else "Dry Van"
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Numeric coercion
        df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
        df["distance"] = df["distance"].where(df["distance"] > 0, self.distance_median_).fillna(self.distance_median_)

        raw_weight = pd.to_numeric(df["weight"], errors="coerce")
        df["weight_was_missing"] = raw_weight.isna().astype(float)
        df["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(float)

        # Sign-flipped weights are valid loads with negated sign (confirmed via CV)
        cleaned_weight = raw_weight.abs()
        cleaned_weight = cleaned_weight.where(
            (cleaned_weight > 0) & (cleaned_weight <= self.max_valid_weight),
            np.nan,
        )
        df["weight_clean"] = cleaned_weight.fillna(self.weight_median_)

        # Categorical cleanup
        df["equipment"] = df["equipment"].fillna(self.equipment_mode_).astype(str).str.strip()

        # Date cleanup
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
        if df["date_dt"].isna().any():
            raise ValueError("Invalid unparseable date values encountered during preprocessing")

        return df


def build_column_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    encoding: str = "onehot",
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create an sklearn ColumnTransformer for numeric imputation/scaling and categorical encoding."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    if encoding == "onehot":
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(f"Unsupported encoding mode: {encoding}")

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", cat_encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
