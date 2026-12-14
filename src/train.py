"""Model benchmarking, chronological CV, hyperparameter tuning, and final training."""

from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor

from src.config import (
    METADATA_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAINED_MODELS_DIR,
)
from src.data_loader import load_train_test
from src.data_validation import validate_train_schema
from src.modeling import FreightRateModel
from src.utils import compute_regression_metrics, ensure_directories, save_json, setup_logging

CHRONO_VALIDATION_MONTHS = [7, 8, 9, 10]


def get_candidate_models() -> list[dict[str, Any]]:
    """Define benchmarked candidate models (baseline through boosted ensembles)."""
    return [
        {
            "name": "LinearRegression (Baseline)",
            "estimator": LinearRegression(),
            "encoding": "onehot",
            "scale_numeric": True,
            "predict_rate_per_mile": False,
        },
        {
            "name": "Ridge (Rate-per-Mile)",
            "estimator": Ridge(alpha=10.0),
            "encoding": "onehot",
            "scale_numeric": True,
            "predict_rate_per_mile": True,
        },
        {
            "name": "RandomForestRegressor (RPM)",
            "estimator": RandomForestRegressor(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=15,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "ExtraTreesRegressor (RPM)",
            "estimator": ExtraTreesRegressor(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "GradientBoostingRegressor (RPM, L1)",
            "estimator": GradientBoostingRegressor(
                loss="absolute_error",
                n_estimators=180,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.8,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "HistGradientBoosting (RPM, L1)",
            "estimator": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=350,
                max_depth=6,
                min_samples_leaf=30,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "XGBRegressor (RPM, L1)",
            "estimator": XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=350,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
    ]


def evaluate_rolling_chronological_cv(
    df: pd.DataFrame, spec: dict[str, Any], logger: logging.Logger
) -> dict[str, Any]:
    """Evaluate a model specification across expanding chronological folds (Months 7..10)."""
    dates = pd.to_datetime(df["date"])
    months = dates.dt.month

    fold_results = []
    start_time = time.perf_counter()

    for val_month in CHRONO_VALIDATION_MONTHS:
        train_mask = months < val_month
        val_mask = months == val_month

        X_tr = df.loc[train_mask].drop(columns=[TARGET_COLUMN])
        y_tr = df.loc[train_mask, TARGET_COLUMN].to_numpy(dtype=float)
        X_va = df.loc[val_mask].drop(columns=[TARGET_COLUMN])
        y_va = df.loc[val_mask, TARGET_COLUMN].to_numpy(dtype=float)

        model = FreightRateModel(
            estimator=spec["estimator"],
            encoding=spec["encoding"],
            scale_numeric=spec["scale_numeric"],
            predict_rate_per_mile=spec["predict_rate_per_mile"],
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)

        metrics = compute_regression_metrics(y_va, preds)
        metrics["val_month"] = int(val_month)
        metrics["n_train"] = int(len(X_tr))
        metrics["n_val"] = int(len(X_va))
        fold_results.append(metrics)

    elapsed = time.perf_counter() - start_time
    mean_metrics = {
        "model_name": spec["name"],
        "mae": float(np.mean([f["mae"] for f in fold_results])),
        "rmse": float(np.mean([f["rmse"] for f in fold_results])),
        "r2": float(np.mean([f["r2"] for f in fold_results])),
        "mape_pct": float(np.mean([f["mape_pct"] for f in fold_results])),
        "median_ae": float(np.mean([f["median_ae"] for f in fold_results])),
        "bias": float(np.mean([f["bias"] for f in fold_results])),
        "mae_std": float(np.std([f["mae"] for f in fold_results])),
        "cv_seconds": round(elapsed, 2),
        "fold_maes": [round(f["mae"], 2) for f in fold_results],
        "folds": fold_results,
    }
    logger.info(
        "%-36s | MAE=$%.2f (±%.2f) | MedAE=$%.2f | RMSE=$%.2f | R2=%.4f | %.1fs",
        spec["name"],
        mean_metrics["mae"],
        mean_metrics["mae_std"],
        mean_metrics["median_ae"],
        mean_metrics["rmse"],
        mean_metrics["r2"],
        elapsed,
    )
    return mean_metrics


def evaluate_unseen_city_holdout(
    df: pd.DataFrame, spec: dict[str, Any], n_holdout_cities: int = 8
) -> dict[str, Any]:
    """Verify spatial generalization when 8 cities are completely unseen (mirroring validation.csv)."""
    rng = np.random.default_rng(RANDOM_SEED)
    all_cities = sorted(set(df["pickup"].unique()) | set(df["delivery"].unique()))
    holdout_cities = set(rng.choice(all_cities, size=n_holdout_cities, replace=False).tolist())

    seen_mask = (~df["pickup"].isin(holdout_cities)) & (~df["delivery"].isin(holdout_cities))
    unseen_mask = ~seen_mask

    X_tr = df.loc[seen_mask].drop(columns=[TARGET_COLUMN])
    y_tr = df.loc[seen_mask, TARGET_COLUMN].to_numpy(dtype=float)
    X_va = df.loc[unseen_mask].drop(columns=[TARGET_COLUMN])
    y_va = df.loc[unseen_mask, TARGET_COLUMN].to_numpy(dtype=float)

    model = FreightRateModel(
        estimator=spec["estimator"],
        encoding=spec["encoding"],
        scale_numeric=spec["scale_numeric"],
        predict_rate_per_mile=spec["predict_rate_per_mile"],
    )
    model.fit(X_tr, y_tr)
    preds = model.predict(X_va)
    metrics = compute_regression_metrics(y_va, preds)
    metrics["holdout_cities"] = sorted(holdout_cities)
    metrics["n_seen_train"] = int(len(X_tr))
    metrics["n_unseen_val"] = int(len(X_va))
    return metrics


def tune_top_candidates(
    df: pd.DataFrame, logger: logging.Logger
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Perform focused hyperparameter tuning for top L1 gradient boosted candidates."""
    tuning_specs = [
        {
            "name": "HistGB (tuned: depth=6, leaf=25, lr=0.05, iter=400)",
            "estimator": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=400,
                max_depth=6,
                min_samples_leaf=25,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "HistGB (tuned: depth=8, leaf=40, lr=0.04, iter=450)",
            "estimator": HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=450,
                max_depth=8,
                min_samples_leaf=40,
                learning_rate=0.04,
                l2_regularization=2.0,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "XGBoost (tuned: depth=6, lr=0.04, iter=450, child=20)",
            "estimator": XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=450,
                max_depth=6,
                learning_rate=0.04,
                min_child_weight=20,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=3.0,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
        {
            "name": "XGBoost (tuned: depth=7, lr=0.03, iter=500, child=30)",
            "estimator": XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                max_depth=7,
                learning_rate=0.03,
                min_child_weight=30,
                subsample=0.8,
                colsample_bytree=0.85,
                reg_lambda=5.0,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            "encoding": "onehot",
            "scale_numeric": False,
            "predict_rate_per_mile": True,
        },
    ]

    results = []
    for spec in tuning_specs:
        res = evaluate_rolling_chronological_cv(df, spec, logger)
        res["spec"] = spec
        results.append(res)

    best_entry = min(results, key=lambda r: r["mae"])
    return best_entry["spec"], results


def _write_comparison_reports(
    all_results: list[dict[str, Any]],
    best_result: dict[str, Any],
    city_holdout_metrics: dict[str, Any],
) -> None:
    """Save CSV and Markdown model comparison tables."""
    rows = []
    for r in all_results:
        rows.append(
            {
                "model_name": r["model_name"],
                "cv_mae": round(r["mae"], 4),
                "cv_mae_std": round(r["mae_std"], 4),
                "cv_median_ae": round(r["median_ae"], 4),
                "cv_rmse": round(r["rmse"], 4),
                "cv_r2": round(r["r2"], 4),
                "cv_mape_pct": round(r["mape_pct"], 4),
                "cv_bias": round(r["bias"], 4),
                "fold_maes": str(r["fold_maes"]),
                "cv_seconds": r["cv_seconds"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    md_lines = [
        "# Model Comparison Report (Rolling Chronological CV: Months 7–10)",
        "",
        "Validation uses expanding-window chronological folds (`M1–6 -> M7`, `M1–7 -> M8`, `M1–8 -> M9`, `M1–9 -> M10`) "
        "to match the future Nov–Dec 2025 evaluation horizon without temporal leakage.",
        "",
        "## Benchmark Results",
        "",
        "| Model | Mean MAE ($) | Std MAE ($) | Median AE ($) | RMSE ($) | R² | MAPE (%) | Fold MAEs (M7..M10) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in comp_df.iterrows():
        md_lines.append(
            f"| {row['model_name']} | {row['cv_mae']:.2f} | {row['cv_mae_std']:.2f} | "
            f"{row['cv_median_ae']:.2f} | {row['cv_rmse']:.2f} | {row['cv_r2']:.4f} | "
            f"{row['cv_mape_pct']:.2f}% | {row['fold_maes']} |"
        )

    md_lines.extend([
        "",
        "## Metric Definitions",
        "- **MAE (Mean Absolute Error)**: Average dollar error per load; directly aligns with carrier/broker pricing error.",
        "- **Median AE**: Robust typical error unaffected by the ~1.4% extreme target outliers.",
        "- **RMSE (Root Mean Squared Error)**: Penalizes large errors quadratically.",
        "- **R²**: Proportion of total freight rate variance explained.",
        "- **MAPE (%)**: Mean absolute percentage error relative to posted rate.",
        "",
        f"## Selected Final Model: `{best_result['model_name']}`",
        f"- **Rolling CV Mean MAE**: \\${best_result['mae']:.2f} (±\\${best_result['mae_std']:.2f})",
        f"- **Rolling CV Median AE**: \\${best_result['median_ae']:.2f}",
        f"- **Rolling CV RMSE**: \\${best_result['rmse']:.2f}",
        f"- **Rolling CV R²**: {best_result['r2']:.4f}",
        "",
        "## Unseen-City Generalization Check (8 Held-Out Cities)",
        f"- **Held-out cities**: {', '.join(city_holdout_metrics['holdout_cities'])}",
        f"- **Seen-city training rows**: {city_holdout_metrics['n_seen_train']:,} | **Unseen-city eval rows**: {city_holdout_metrics['n_unseen_val']:,}",
        f"- **Unseen-city MAE**: \\${city_holdout_metrics['mae']:.2f} | **Median AE**: \\${city_holdout_metrics['median_ae']:.2f} | **R²**: {city_holdout_metrics['r2']:.4f}",
    ])
    (METRICS_DIR / "model_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def train_and_select_model(logger: logging.Logger | None = None) -> dict[str, Any]:
    """Run full benchmark, tuning, unseen-city verification, and fit final model on all 48,000 rows."""
    log = logger or setup_logging("train", "train.log")
    ensure_directories([TRAINED_MODELS_DIR, METADATA_DIR, METRICS_DIR])

    df = load_train_test()
    validate_train_schema(df)
    log.info("Loaded train_test dataset: %d rows, %d columns", len(df), df.shape[1])

    # 1. Benchmark all base candidates
    candidates = get_candidate_models()
    base_results = []
    for spec in candidates:
        res = evaluate_rolling_chronological_cv(df, spec, log)
        res["spec"] = spec
        base_results.append(res)

    # 2. Focused tuning on top L1 GBDT families
    log.info("Running focused hyperparameter tuning for top L1 GBDT candidates...")
    best_tuned_spec, tuned_results = tune_top_candidates(df, log)

    all_results = base_results + tuned_results
    best_overall = min(all_results, key=lambda r: r["mae"])
    selected_spec = best_overall["spec"]
    log.info("Selected best model by chronological MAE: %s (MAE=$%.2f)", selected_spec["name"], best_overall["mae"])

    # 3. Verify unseen-city spatial generalization
    city_holdout_metrics = evaluate_unseen_city_holdout(df, selected_spec)
    log.info(
        "Unseen-city holdout (8 cities): MAE=$%.2f, MedAE=$%.2f, R2=%.4f",
        city_holdout_metrics["mae"],
        city_holdout_metrics["median_ae"],
        city_holdout_metrics["r2"],
    )

    # 4. Fit final model on 100% of labeled development data (48,000 rows)
    X_full = df.drop(columns=[TARGET_COLUMN])
    y_full = df[TARGET_COLUMN].to_numpy(dtype=float)

    final_model = FreightRateModel(
        estimator=selected_spec["estimator"],
        encoding=selected_spec["encoding"],
        scale_numeric=selected_spec["scale_numeric"],
        predict_rate_per_mile=selected_spec["predict_rate_per_mile"],
    )
    final_model.fit(X_full, y_full)

    model_path = TRAINED_MODELS_DIR / "final_model.joblib"
    joblib.dump(final_model, model_path)
    log.info("Saved serialized final model to %s", model_path)

    # Save reports and metadata
    _write_comparison_reports(all_results, best_overall, city_holdout_metrics)

    metadata = {
        "selected_model_name": selected_spec["name"],
        "estimator_class": type(selected_spec["estimator"]).__name__,
        "estimator_params": selected_spec["estimator"].get_params(),
        "predict_rate_per_mile": selected_spec["predict_rate_per_mile"],
        "encoding": selected_spec["encoding"],
        "scale_numeric": selected_spec["scale_numeric"],
        "feature_names": final_model.get_feature_names(),
        "dropped_columns": ["load_id", "quote_signal", "market_index", "posted_rate"],
        "drop_reasons": {
            "quote_signal": "Severe monthly regime drift (positive M1-3/6/9, inverted M4-5/7/10, pure noise M8 & Val M11-12); absent in December inputs.",
            "market_index": "Out-of-time distribution shift degraded chronological MAE ($136 vs $103); absent in December inputs.",
        },
        "training_rows": int(len(df)),
        "random_seed": RANDOM_SEED,
        "rolling_cv_metrics": {k: v for k, v in best_overall.items() if k != "spec"},
        "unseen_city_holdout_metrics": city_holdout_metrics,
        "model_path": str(model_path),
    }
    save_json(metadata, METADATA_DIR / "model_metadata.json")
    return metadata


if __name__ == "__main__":
    train_and_select_model()
