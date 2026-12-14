"""Reusable model wrapper and pipeline builder for freight rate prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    CATEGORICAL_MODEL_FEATURES,
    NUMERIC_MODEL_FEATURES,
    FreightFeatureEngineer,
)
from src.preprocessing import CityCoordinateMapper, FreightDataCleaner, build_column_preprocessor


class FreightRateModel(BaseEstimator, RegressorMixin):
    """End-to-end freight rate regressor supporting direct or rate-per-mile target formulation."""

    def __init__(
        self,
        estimator: Any,
        encoding: str = "onehot",
        scale_numeric: bool = False,
        predict_rate_per_mile: bool = True,
        min_predicted_rate: float = 10.0,
    ) -> None:
        self.estimator = estimator
        self.encoding = encoding
        self.scale_numeric = scale_numeric
        self.predict_rate_per_mile = predict_rate_per_mile
        self.min_predicted_rate = min_predicted_rate

    def _build_feature_pipeline(self) -> Pipeline:
        col_prep = build_column_preprocessor(
            numeric_features=NUMERIC_MODEL_FEATURES,
            categorical_features=CATEGORICAL_MODEL_FEATURES,
            encoding=self.encoding,
            scale_numeric=self.scale_numeric,
        )
        return Pipeline(
            steps=[
                ("coords", CityCoordinateMapper()),
                ("clean", FreightDataCleaner()),
                ("features", FreightFeatureEngineer()),
                ("preprocess", col_prep),
            ]
        )

    def _clean_distance_array(self, X: pd.DataFrame) -> np.ndarray:
        cleaner = self.feature_pipeline_.named_steps["clean"]
        fallback = getattr(cleaner, "distance_median_", 950.0)
        dist = pd.to_numeric(X["distance"], errors="coerce")
        dist = dist.where(dist > 0, fallback).fillna(fallback)
        return np.clip(dist.to_numpy(dtype=float), 1.0, None)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "FreightRateModel":
        self.feature_pipeline_ = self._build_feature_pipeline()
        X_trans = self.feature_pipeline_.fit_transform(X, y)

        y_arr = np.asarray(y, dtype=float)
        if self.predict_rate_per_mile:
            target = y_arr / self._clean_distance_array(X)
        else:
            target = y_arr

        self.regressor_ = clone(self.estimator)
        self.regressor_.fit(X_trans, target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_trans = self.feature_pipeline_.transform(X)
        raw_pred = np.asarray(self.regressor_.predict(X_trans), dtype=float)

        if self.predict_rate_per_mile:
            preds = raw_pred * self._clean_distance_array(X)
        else:
            preds = raw_pred

        return np.clip(preds, self.min_predicted_rate, None)

    def get_feature_names(self) -> list[str]:
        """Return transformed feature names after ColumnTransformer."""
        prep = self.feature_pipeline_.named_steps["preprocess"]
        return list(prep.get_feature_names_out())
