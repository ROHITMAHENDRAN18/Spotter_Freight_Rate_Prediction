"""Tests verifying the official Spotter scorer execution and outputs."""

from __future__ import annotations

import subprocess
import sys

from src.config import DECEMBER_CHART_PATH, DECEMBER_OUTPUT_PATH, PROJECT_ROOT, VALIDATION_PREDICTIONS_PATH


def test_official_scorer_passes_and_creates_chart() -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "score.py"),
        "--predictions",
        str(VALIDATION_PREDICTIONS_PATH),
        "--december-predictions",
        str(DECEMBER_OUTPUT_PATH),
    ]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"score.py failed: {result.stderr}\n{result.stdout}"
    assert "Validated 12,000 final predictions." in result.stdout
    assert "Validated 31 fixed December predictions." in result.stdout
    assert DECEMBER_CHART_PATH.is_file()
    assert DECEMBER_CHART_PATH.stat().st_size > 10_000
