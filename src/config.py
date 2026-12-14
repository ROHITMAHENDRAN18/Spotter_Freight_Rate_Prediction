"""Central configuration for Spotter Freight Rate Prediction."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRAIN_TEST_PATH = DATA_DIR / "train_test.csv"
TRAIN_TEST_FALLBACK_PATH = PROJECT_ROOT / "train-test.csv"

VALIDATION_PATH = DATA_DIR / "validation.csv"
VALIDATION_FALLBACK_PATH = PROJECT_ROOT / "validation.csv"

VALIDATION_TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
VALIDATION_TEMPLATE_FALLBACK_PATH = PROJECT_ROOT / "validation-predictions-template.csv"

DECEMBER_INPUTS_RAW_PATH = PROJECT_ROOT / "december-chart-inputs.csv"
DECEMBER_OUTPUT_PATH = DATA_DIR / "december_chart_inputs.csv"

VALIDATION_PREDICTIONS_PATH = PROJECT_ROOT / "validation_predictions.csv"

MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
METADATA_DIR = MODELS_DIR / "metadata"

REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_REPORTS_DIR = REPORTS_DIR / "eda"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.md"
REPORT_PDF_PATH = REPORTS_DIR / "spotter_assessment_report.pdf"
LOOM_SCRIPT_PATH = REPORTS_DIR / "loom_presentation_script.md"

SCORER_RESULTS_DIR = PROJECT_ROOT / "scorer_results"
DECEMBER_CHART_PATH = SCORER_RESULTS_DIR / "candidate_december.png"
LOGS_DIR = PROJECT_ROOT / "logs"

TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"
DATE_COLUMN = "date"

RANDOM_SEED = 42

DECEMBER_FIXED_INPUTS = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360.0,
    "equipment": "Dry Van",
    "weight": 32_000.0,
}

EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31
