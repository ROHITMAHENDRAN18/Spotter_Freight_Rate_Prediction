"""Schema and data-integrity validation checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DECEMBER_FIXED_INPUTS, EXPECTED_DECEMBER_ROWS, EXPECTED_VALIDATION_ROWS

TRAIN_REQUIRED_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

VALIDATION_REQUIRED_COLUMNS = [col for col in TRAIN_REQUIRED_COLUMNS if col != "posted_rate"]

DECEMBER_REQUIRED_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def validate_columns(df: pd.DataFrame, required_columns: list[str], name: str) -> None:
    """Assert that required columns exist in exact expected names."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_train_schema(df: pd.DataFrame) -> None:
    """Validate development dataset schema."""
    validate_columns(df, TRAIN_REQUIRED_COLUMNS, "train_test")
    if df.empty:
        raise ValueError("train_test dataset is empty")
    if df["load_id"].isna().any():
        raise ValueError("train_test contains missing load_id values")
    if (pd.to_numeric(df["posted_rate"], errors="coerce") <= 0).any():
        raise ValueError("train_test contains non-positive posted_rate values")


def validate_validation_schema(df: pd.DataFrame) -> None:
    """Validate validation dataset schema and row count."""
    validate_columns(df, VALIDATION_REQUIRED_COLUMNS, "validation")
    if len(df) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_ROWS} validation rows, got {len(df)}")
    if df["load_id"].isna().any() or df["load_id"].duplicated().any():
        raise ValueError("validation contains missing or duplicate load_id values")


def validate_validation_predictions_df(
    predictions: pd.DataFrame, template: pd.DataFrame
) -> None:
    """Verify final validation_predictions.csv matches template and scorer requirements."""
    if list(predictions.columns) != ["load_id", "predicted_rate"]:
        raise ValueError(f"Invalid prediction columns: {list(predictions.columns)}")
    if len(predictions) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_ROWS} prediction rows, got {len(predictions)}")
    if predictions["load_id"].isna().any() or predictions["load_id"].duplicated().any():
        raise ValueError("Predictions contain missing or duplicate load_id values")
    if not predictions["load_id"].equals(template["load_id"]):
        raise ValueError("Prediction load_id order/values do not match template exactly")

    rates = pd.to_numeric(predictions["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all():
        raise ValueError("Predictions contain NaN or infinite predicted_rate values")
    if (rates <= 0).any():
        raise ValueError("Predictions contain non-positive predicted_rate values")


def validate_december_predictions_df(df: pd.DataFrame) -> None:
    """Verify completed December predictions match scorer requirements."""
    if list(df.columns) != DECEMBER_REQUIRED_COLUMNS:
        raise ValueError(f"Invalid December columns: {list(df.columns)}")
    if len(df) != EXPECTED_DECEMBER_ROWS:
        raise ValueError(f"Expected {EXPECTED_DECEMBER_ROWS} December rows, got {len(df)}")

    dates = pd.to_datetime(df["date"], errors="coerce")
    expected_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    if dates.isna().any() or dates.duplicated().any() or set(dates) != set(expected_dates):
        raise ValueError("December dates must cover 2025-12-01 to 2025-12-31 without duplicates")

    if not df["pickup"].eq(DECEMBER_FIXED_INPUTS["pickup"]).all():
        raise ValueError("December pickup modified unexpectedly")
    if not df["delivery"].eq(DECEMBER_FIXED_INPUTS["delivery"]).all():
        raise ValueError("December delivery modified unexpectedly")
    if not np.isclose(df["distance"], DECEMBER_FIXED_INPUTS["distance"]).all():
        raise ValueError("December distance modified unexpectedly")
    if not df["equipment"].eq(DECEMBER_FIXED_INPUTS["equipment"]).all():
        raise ValueError("December equipment modified unexpectedly")
    if not np.isclose(df["weight"], DECEMBER_FIXED_INPUTS["weight"]).all():
        raise ValueError("December weight modified unexpectedly")

    rates = pd.to_numeric(df["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("December predicted_rate values must be finite and strictly positive")
