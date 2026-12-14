"""Standalone verification script for validation and December prediction deliverables."""

from __future__ import annotations

import pandas as pd

from src.config import DECEMBER_OUTPUT_PATH, VALIDATION_PREDICTIONS_PATH
from src.data_loader import load_december_inputs, load_validation_template
from src.data_validation import validate_december_predictions_df, validate_validation_predictions_df


def verify_all_outputs() -> None:
    """Verify validation_predictions.csv and data/december_chart_inputs.csv strictly."""
    if not VALIDATION_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Missing {VALIDATION_PREDICTIONS_PATH}")
    if not DECEMBER_OUTPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing {DECEMBER_OUTPUT_PATH}")

    val_preds = pd.read_csv(VALIDATION_PREDICTIONS_PATH)
    template = load_validation_template()
    validate_validation_predictions_df(val_preds, template)

    dec_preds = pd.read_csv(DECEMBER_OUTPUT_PATH)
    validate_december_predictions_df(dec_preds)

    raw_dec = load_december_inputs()
    if not raw_dec["predicted_rate"].isna().all():
        raise ValueError("Original december-chart-inputs.csv was unexpectedly modified")

    print(
        f"VERIFIED: {len(val_preds):,} validation predictions "
        f"(min=${val_preds['predicted_rate'].min():.2f}, max=${val_preds['predicted_rate'].max():.2f})"
    )
    print(
        f"VERIFIED: {len(dec_preds)} December predictions "
        f"(min=${dec_preds['predicted_rate'].min():.2f}, max=${dec_preds['predicted_rate'].max():.2f})"
    )
    print("VERIFIED: Original december-chart-inputs.csv remains unmodified.")


if __name__ == "__main__":
    verify_all_outputs()
