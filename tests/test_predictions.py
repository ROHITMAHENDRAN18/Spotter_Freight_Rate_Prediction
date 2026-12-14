"""Tests for saved model loading, validation predictions, and December predictions."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FIXED_INPUTS,
    DECEMBER_OUTPUT_PATH,
    EXPECTED_DECEMBER_ROWS,
    EXPECTED_VALIDATION_ROWS,
    TRAINED_MODELS_DIR,
    VALIDATION_PREDICTIONS_PATH,
)
from src.data_loader import load_validation, load_validation_template


def test_saved_model_reload_and_inference() -> None:
    model_path = TRAINED_MODELS_DIR / "final_model.joblib"
    assert model_path.is_file(), "final_model.joblib must exist"
    model = joblib.load(model_path)

    val_sample = load_validation().head(25)
    preds = model.predict(val_sample)
    assert preds.shape == (25,)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


def test_validation_predictions_csv_schema_and_values() -> None:
    assert VALIDATION_PREDICTIONS_PATH.is_file(), "validation_predictions.csv must exist"
    preds_df = pd.read_csv(VALIDATION_PREDICTIONS_PATH)
    template_df = load_validation_template()

    assert list(preds_df.columns) == ["load_id", "predicted_rate"]
    assert len(preds_df) == EXPECTED_VALIDATION_ROWS
    assert preds_df["load_id"].isna().sum() == 0
    assert preds_df["load_id"].duplicated().sum() == 0
    assert preds_df["load_id"].equals(template_df["load_id"])

    rates = pd.to_numeric(preds_df["predicted_rate"], errors="coerce")
    assert rates.notna().all()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()


def test_december_predictions_csv_schema_and_fixed_inputs() -> None:
    assert DECEMBER_OUTPUT_PATH.is_file(), "data/december_chart_inputs.csv must exist"
    dec_df = pd.read_csv(DECEMBER_OUTPUT_PATH)

    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec_df.columns) == expected_cols
    assert len(dec_df) == EXPECTED_DECEMBER_ROWS

    dates = pd.to_datetime(dec_df["date"], errors="coerce")
    assert dates.notna().all()
    assert dates.duplicated().sum() == 0
    assert set(dates) == set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))

    assert dec_df["pickup"].eq(DECEMBER_FIXED_INPUTS["pickup"]).all()
    assert dec_df["delivery"].eq(DECEMBER_FIXED_INPUTS["delivery"]).all()
    assert np.isclose(dec_df["distance"], DECEMBER_FIXED_INPUTS["distance"]).all()
    assert dec_df["equipment"].eq(DECEMBER_FIXED_INPUTS["equipment"]).all()
    assert np.isclose(dec_df["weight"], DECEMBER_FIXED_INPUTS["weight"]).all()

    rates = pd.to_numeric(dec_df["predicted_rate"], errors="coerce")
    assert rates.notna().all()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()
