"""Generate December 2025 fixed-route predictions using the final trained model."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import DECEMBER_INPUTS_RAW_PATH, DECEMBER_OUTPUT_PATH, TRAINED_MODELS_DIR
from src.data_loader import load_december_inputs
from src.data_validation import validate_december_predictions_df
from src.modeling import FreightRateModel
from src.utils import setup_logging


def generate_december_predictions(
    output_path: Path = DECEMBER_OUTPUT_PATH,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Predict all 31 dates of December 2025 using the saved final model without modifying raw input."""
    log = logger or setup_logging("december_predict", "december_predict.log")

    raw_dec_df = load_december_inputs(DECEMBER_INPUTS_RAW_PATH)
    model_path = TRAINED_MODELS_DIR / "final_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found at {model_path}")

    model: FreightRateModel = joblib.load(model_path)
    preds = np.round(model.predict(raw_dec_df), 2)

    completed_df = raw_dec_df.copy()
    completed_df["predicted_rate"] = preds

    validate_december_predictions_df(completed_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_df.to_csv(output_path, index=False)

    log.info(
        "Saved %d December predictions to %s | min=$%.2f, median=$%.2f, mean=$%.2f, max=$%.2f",
        len(completed_df),
        output_path,
        float(completed_df["predicted_rate"].min()),
        float(completed_df["predicted_rate"].median()),
        float(completed_df["predicted_rate"].mean()),
        float(completed_df["predicted_rate"].max()),
    )
    return completed_df


if __name__ == "__main__":
    generate_december_predictions()
