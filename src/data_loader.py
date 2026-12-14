"""Dataset loading utilities with fallback path resolution."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    DECEMBER_INPUTS_RAW_PATH,
    DECEMBER_OUTPUT_PATH,
    TRAIN_TEST_FALLBACK_PATH,
    TRAIN_TEST_PATH,
    VALIDATION_FALLBACK_PATH,
    VALIDATION_PATH,
    VALIDATION_TEMPLATE_FALLBACK_PATH,
    VALIDATION_TEMPLATE_PATH,
)


def _resolve_existing_path(primary: Path, fallback: Path | None = None) -> Path:
    if primary.is_file():
        return primary
    if fallback is not None and fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Required dataset not found at {primary}" + (f" or {fallback}" if fallback else ""))


def load_train_test(path: Path | None = None) -> pd.DataFrame:
    """Load the labeled development dataset."""
    resolved = path if path is not None else _resolve_existing_path(TRAIN_TEST_PATH, TRAIN_TEST_FALLBACK_PATH)
    return pd.read_csv(resolved)


def load_validation(path: Path | None = None) -> pd.DataFrame:
    """Load the unlabeled validation dataset (12,000 rows)."""
    resolved = path if path is not None else _resolve_existing_path(VALIDATION_PATH, VALIDATION_FALLBACK_PATH)
    return pd.read_csv(resolved)


def load_validation_template(path: Path | None = None) -> pd.DataFrame:
    """Load the validation predictions template."""
    resolved = path if path is not None else _resolve_existing_path(
        VALIDATION_TEMPLATE_PATH, VALIDATION_TEMPLATE_FALLBACK_PATH
    )
    return pd.read_csv(resolved)


def load_december_inputs(path: Path | None = None) -> pd.DataFrame:
    """Load the original unmodified December 2025 chart inputs."""
    resolved = path if path is not None else _resolve_existing_path(
        DECEMBER_INPUTS_RAW_PATH, DECEMBER_OUTPUT_PATH
    )
    return pd.read_csv(resolved)
