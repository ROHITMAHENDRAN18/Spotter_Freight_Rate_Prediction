"""Tests for dataset loading and schema validation."""

from __future__ import annotations

import pandas as pd

from src.config import DECEMBER_FIXED_INPUTS, EXPECTED_DECEMBER_ROWS, EXPECTED_VALIDATION_ROWS
from src.data_loader import (
    load_december_inputs,
    load_train_test,
    load_validation,
    load_validation_template,
)
from src.data_validation import (
    DECEMBER_REQUIRED_COLUMNS,
    TRAIN_REQUIRED_COLUMNS,
    VALIDATION_REQUIRED_COLUMNS,
    validate_train_schema,
    validate_validation_schema,
)


def test_train_test_schema_and_target() -> None:
    df = load_train_test()
    validate_train_schema(df)
    assert list(df.columns) == TRAIN_REQUIRED_COLUMNS
    assert len(df) == 48_000
    assert df["load_id"].duplicated().sum() == 0
    assert (df["posted_rate"] > 0).all()


def test_validation_schema_and_ids() -> None:
    val_df = load_validation()
    template_df = load_validation_template()
    validate_validation_schema(val_df)
    assert list(val_df.columns) == VALIDATION_REQUIRED_COLUMNS
    assert len(val_df) == EXPECTED_VALIDATION_ROWS
    assert len(template_df) == EXPECTED_VALIDATION_ROWS
    assert set(val_df["load_id"]) == set(template_df["load_id"])


def test_december_raw_inputs_unchanged() -> None:
    dec_df = load_december_inputs()
    assert list(dec_df.columns) == DECEMBER_REQUIRED_COLUMNS
    assert len(dec_df) == EXPECTED_DECEMBER_ROWS
    dates = pd.to_datetime(dec_df["date"])
    assert set(dates) == set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    assert dec_df["pickup"].eq(DECEMBER_FIXED_INPUTS["pickup"]).all()
    assert dec_df["delivery"].eq(DECEMBER_FIXED_INPUTS["delivery"]).all()
    assert dec_df["equipment"].eq(DECEMBER_FIXED_INPUTS["equipment"]).all()
