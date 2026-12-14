"""End-to-end orchestration CLI for Spotter Freight Rate Prediction."""

from __future__ import annotations

import argparse

from src.december_predict import generate_december_predictions
from src.eda import run_eda
from src.evaluate import evaluate_saved_model
from src.predict import generate_validation_predictions
from src.train import train_and_select_model
from src.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Spotter Freight Rate Prediction pipeline.")
    parser.add_argument(
        "--stage",
        choices=["all", "eda", "train", "evaluate", "predict", "december"],
        default="all",
        help="Pipeline stage to execute.",
    )
    args = parser.parse_args()
    logger = setup_logging("main", "pipeline.log")

    if args.stage in ("all", "eda"):
        run_eda(logger)
    if args.stage in ("all", "train"):
        train_and_select_model(logger)
    if args.stage in ("all", "evaluate"):
        evaluate_saved_model(logger)
    if args.stage in ("all", "predict"):
        generate_validation_predictions(logger=logger)
    if args.stage in ("all", "december"):
        generate_december_predictions(logger=logger)


if __name__ == "__main__":
    main()
