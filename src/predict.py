"""Generate and verify 12,000 validation predictions."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import TRAINED_MODELS_DIR, VALIDATION_PREDICTIONS_PATH
from src.data_loader import load_validation, load_validation_template
from src.data_validation import validate_validation_predictions_df, validate_validation_schema
from src.modeling import FreightRateModel
from src.utils import setup_logging


def generate_validation_predictions(
    output_path: Path = VALIDATION_PREDICTIONS_PATH,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Run final trained model on validation.csv and fill template safely."""
    log = logger or setup_logging("predict", "predict.log")

    val_df = load_validation()
    validate_validation_schema(val_df)
    template_df = load_validation_template()

    model_path = TRAINED_MODELS_DIR / "final_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found at {model_path}")

    model: FreightRateModel = joblib.load(model_path)
    raw_preds = np.round(model.predict(val_df), 2)

    pred_map = dict(zip(val_df["load_id"].astype(str), raw_preds))
    result = template_df[["load_id"]].copy()
    result["predicted_rate"] = result["load_id"].astype(str).map(pred_map)

    validate_validation_predictions_df(result, template_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    log.info(
        "Saved %d validation predictions to %s | min=$%.2f, median=$%.2f, mean=$%.2f, max=$%.2f",
        len(result),
        output_path,
        float(result["predicted_rate"].min()),
        float(result["predicted_rate"].median()),
        float(result["predicted_rate"].mean()),
        float(result["predicted_rate"].max()),
    )
    return result


if __name__ == "__main__":
    generate_validation_predictions()
