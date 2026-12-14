"""Model evaluation, reload verification, and diagnostic plotting."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, METADATA_DIR, METRICS_DIR, TARGET_COLUMN, TRAINED_MODELS_DIR
from src.data_loader import load_train_test
from src.modeling import FreightRateModel
from src.utils import compute_regression_metrics, ensure_directories, load_json, save_json, setup_logging

PRIMARY_COLOR = "#064A56"
ACCENT_COLOR = "#D95D39"


def evaluate_saved_model(logger: logging.Logger | None = None) -> dict[str, Any]:
    """Verify saved model reloadability and generate diagnostic evaluation plots."""
    log = logger or setup_logging("evaluate", "evaluate.log")
    ensure_directories([FIGURES_DIR, METRICS_DIR])

    model_path = TRAINED_MODELS_DIR / "final_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    loaded_model: FreightRateModel = joblib.load(model_path)
    metadata = load_json(METADATA_DIR / "model_metadata.json")
    df = load_train_test()

    # Reload sanity check on sample rows
    sample = df.head(50).drop(columns=[TARGET_COLUMN])
    sample_preds = loaded_model.predict(sample)
    if not np.isfinite(sample_preds).all() or (sample_preds <= 0).any():
        raise ValueError("Reloaded model produced invalid predictions on smoke check")

    # Out-of-time M9-10 diagnostic plot using cloned estimator trained on M1-8
    dates = pd.to_datetime(df["date"])
    train_mask = dates.dt.month <= 8
    val_mask = dates.dt.month >= 9
    X_tr = df.loc[train_mask].drop(columns=[TARGET_COLUMN])
    y_tr = df.loc[train_mask, TARGET_COLUMN].to_numpy(dtype=float)
    X_va = df.loc[val_mask].drop(columns=[TARGET_COLUMN])
    y_va = df.loc[val_mask, TARGET_COLUMN].to_numpy(dtype=float)

    holdout_model = FreightRateModel(
        estimator=loaded_model.estimator,
        encoding=loaded_model.encoding,
        scale_numeric=loaded_model.scale_numeric,
        predict_rate_per_mile=loaded_model.predict_rate_per_mile,
    )
    holdout_model.fit(X_tr, y_tr)
    holdout_preds = holdout_model.predict(X_va)
    holdout_metrics = compute_regression_metrics(y_va, holdout_preds)

    # 1. Model comparison chart
    comp_path = METRICS_DIR / "model_comparison.csv"
    if comp_path.is_file():
        comp_df = pd.read_csv(comp_path).sort_values("cv_mae", ascending=True)
        fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=160)
        colors = [ACCENT_COLOR if i == 0 else PRIMARY_COLOR for i in range(len(comp_df))]
        ax.barh(comp_df["model_name"][::-1], comp_df["cv_mae"][::-1], color=colors[::-1])
        ax.set_xlabel("Rolling Chronological CV Mean MAE ($)")
        ax.set_title("Model Benchmark Comparison (Lower MAE is Better)", fontweight="bold")
        for idx, val in enumerate(comp_df["cv_mae"][::-1]):
            ax.text(val + 1.5, idx, f"${val:.2f}", va="center", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "model_comparison_mae.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Actual vs Predicted & Residual diagnostics on M9-10 holdout
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    sample_idx = np.random.default_rng(42).choice(len(y_va), size=min(4000, len(y_va)), replace=False)
    axes[0].scatter(y_va[sample_idx], holdout_preds[sample_idx], alpha=0.35, s=14, color=PRIMARY_COLOR)
    lim = float(np.percentile(y_va, 99))
    axes[0].plot([0, lim], [0, lim], color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label="Ideal y = x")
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_xlabel("Actual Posted Rate ($)")
    axes[0].set_ylabel("Predicted Rate ($)")
    axes[0].set_title("Holdout (Sep–Oct 2025): Actual vs Predicted", fontweight="bold")
    axes[0].legend()

    residuals = y_va - holdout_preds
    clipped_resid = np.clip(residuals, -600, 600)
    sns.histplot(clipped_resid, bins=60, kde=True, color=PRIMARY_COLOR, ax=axes[1])
    axes[1].axvline(0, color=ACCENT_COLOR, linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual (Actual - Predicted, clipped ±$600)")
    axes[1].set_title(
        f"Holdout Residual Distribution (MedAE=\\${holdout_metrics['median_ae']:.2f})",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "holdout_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature importances if supported
    reg = loaded_model.regressor_
    if hasattr(reg, "feature_importances_"):
        feat_names = loaded_model.get_feature_names()
        imp_df = pd.DataFrame({"feature": feat_names, "importance": reg.feature_importances_})
        imp_df = imp_df.sort_values("importance", ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
        sns.barplot(data=imp_df, y="feature", x="importance", color=PRIMARY_COLOR, ax=ax)
        ax.set_title("Top 15 Model Feature Importances", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)

    eval_summary = {
        "model_reload_verified": True,
        "selected_model": metadata["selected_model_name"],
        "rolling_cv_metrics": metadata["rolling_cv_metrics"],
        "sep_oct_holdout_metrics": holdout_metrics,
    }
    save_json(eval_summary, METRICS_DIR / "evaluation_summary.json")
    log.info(
        "Evaluation complete. Sep–Oct holdout MAE=$%.2f, MedAE=$%.2f, R2=%.4f",
        holdout_metrics["mae"],
        holdout_metrics["median_ae"],
        holdout_metrics["r2"],
    )
    return eval_summary


if __name__ == "__main__":
    evaluate_saved_model()
