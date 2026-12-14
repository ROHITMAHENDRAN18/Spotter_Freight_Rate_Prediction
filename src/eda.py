"""Comprehensive Exploratory Data Analysis (EDA) module for Spotter Freight Rate Prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_REPORTS_DIR, EDA_SUMMARY_PATH
from src.data_loader import load_december_inputs, load_train_test, load_validation
from src.utils import ensure_directories, save_json, setup_logging

sns.set_theme(style="whitegrid", context="notebook")
PRIMARY_COLOR = "#064A56"
ACCENT_COLOR = "#D95D39"
SECONDARY_COLOR = "#2E8B57"


def _compute_haversine_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles between two coordinate pairs."""
    r_miles = 3958.8
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_miles * c


def analyze_dataset_profile(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Return structured shape, missing, duplicate, and anomaly statistics."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_counts = df.isna().sum().to_dict()
    missing_pct = (df.isna().mean() * 100).round(3).to_dict()

    profile: dict[str, Any] = {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "missing_pct": {k: float(v) for k, v in missing_pct.items()},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_load_id": int(df["load_id"].duplicated().sum()) if "load_id" in df.columns else 0,
        "negative_counts": {},
        "zero_counts": {},
    }

    for col in numeric_cols:
        series = df[col].dropna()
        profile["negative_counts"][col] = int((series < 0).sum())
        profile["zero_counts"][col] = int((series == 0).sum())

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        profile["date_min"] = str(dates.min().date()) if not dates.isna().all() else None
        profile["date_max"] = str(dates.max().date()) if not dates.isna().all() else None
        profile["invalid_dates"] = int(dates.isna().sum())
        profile["unique_dates"] = int(dates.nunique())

    for cat_col in ["pickup", "delivery", "equipment"]:
        if cat_col in df.columns:
            profile[f"unique_{cat_col}"] = int(df[cat_col].nunique(dropna=True))

    return profile


def _save_eda_charts(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Generate and save all EDA charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    train = train_df.copy()
    train["date_dt"] = pd.to_datetime(train["date"])
    train["rate_per_mile"] = train["posted_rate"] / train["distance"].replace(0, np.nan)

    # 1. Target distribution (posted_rate and log / rate_per_mile)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    sns.histplot(train["posted_rate"], bins=60, kde=True, color=PRIMARY_COLOR, ax=axes[0])
    axes[0].set_title("Posted Rate Distribution ($)", fontweight="bold")
    axes[0].set_xlabel("posted_rate ($)")
    sns.histplot(train["rate_per_mile"].dropna(), bins=60, kde=True, color=SECONDARY_COLOR, ax=axes[1])
    axes[1].set_title("Rate per Mile Distribution ($/mi)", fontweight="bold")
    axes[1].set_xlabel("posted_rate / distance ($/mile)")
    fig.tight_layout()
    p = out_dir / "01_target_distribution.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 2. Numerical feature distributions
    num_features = ["distance", "weight", "market_index", "quote_signal"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    for ax, col in zip(axes.flat, num_features):
        sns.histplot(train[col].dropna(), bins=50, kde=True, color=PRIMARY_COLOR, ax=ax, label="Train")
        if col in val_df.columns:
            sns.kdeplot(val_df[col].dropna(), color=ACCENT_COLOR, linewidth=2, ax=ax, label="Validation")
        ax.set_title(f"{col} Distribution (Train vs Validation)", fontweight="bold")
        ax.legend()
    fig.tight_layout()
    p = out_dir / "02_numerical_distributions.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 3. Missing value visualization
    miss_train = train_df.isna().sum()
    miss_val = val_df.isna().sum().reindex(train_df.columns, fill_value=0)
    miss_df = pd.DataFrame({"Train/Test": miss_train, "Validation": miss_val})
    miss_df = miss_df[miss_df.sum(axis=1) > 0]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=160)
    if not miss_df.empty:
        miss_df.plot(kind="bar", ax=ax, color=[PRIMARY_COLOR, ACCENT_COLOR])
        ax.set_title("Missing Values by Column (Train/Test vs Validation)", fontweight="bold")
        ax.set_ylabel("Missing Row Count")
        ax.tick_params(axis="x", rotation=25)
    else:
        ax.text(0.5, 0.5, "No Missing Values Found", ha="center", va="center")
    fig.tight_layout()
    p = out_dir / "03_missing_values.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 4. Correlation heatmap
    corr_cols = [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "distance", "weight", "market_index", "quote_signal", "posted_rate",
    ]
    corr = train[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("Numeric Feature Correlation Matrix", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "04_correlation_heatmap.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 5. Equipment distribution and posted_rate by equipment
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    eq_counts = train["equipment"].value_counts(dropna=False)
    sns.barplot(x=eq_counts.index.astype(str), y=eq_counts.values, color=PRIMARY_COLOR, ax=axes[0])
    axes[0].set_title("Equipment Category Counts (Train/Test)", fontweight="bold")
    axes[0].set_ylabel("Count")
    sns.boxplot(data=train, x="equipment", y="rate_per_mile", color=SECONDARY_COLOR, ax=axes[1])
    axes[1].set_title("Rate per Mile by Equipment", fontweight="bold")
    axes[1].set_ylabel("posted_rate / distance ($/mi)")
    fig.tight_layout()
    p = out_dir / "05_equipment_analysis.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 6. Freight distance & weight distributions + anomalies
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    sns.boxplot(x=train["distance"], color=PRIMARY_COLOR, ax=axes[0])
    axes[0].set_title("Freight Distance Boxplot (miles)", fontweight="bold")
    sns.boxplot(x=train["weight"].dropna(), color=ACCENT_COLOR, ax=axes[1])
    axes[1].set_title("Weight Boxplot (including negative anomalies)", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "06_distance_weight_outliers.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 7. Date trends (monthly/daily posted_rate, rate_per_mile, and market_index)
    daily = (
        train.groupby("date_dt")
        .agg(
            mean_rate=("posted_rate", "mean"),
            mean_rpm=("rate_per_mile", "mean"),
            mean_market=("market_index", "mean"),
            load_count=("load_id", "count"),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), dpi=160, sharex=True)
    axes[0].plot(daily["date_dt"], daily["mean_rate"], color=PRIMARY_COLOR, linewidth=1.4)
    axes[0].set_title("Daily Average Posted Rate ($)", fontweight="bold")
    axes[1].plot(daily["date_dt"], daily["mean_rpm"], color=SECONDARY_COLOR, linewidth=1.4)
    axes[1].set_title("Daily Average Rate per Mile ($/mi)", fontweight="bold")
    axes[2].plot(daily["date_dt"], daily["mean_market"], color=ACCENT_COLOR, linewidth=1.4)
    axes[2].set_title("Daily Average Market Index", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "07_date_trends.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 8. Location analysis (top 15 pickup & delivery cities)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=160)
    top_pickups = train["pickup"].value_counts().head(15)
    top_deliveries = train["delivery"].value_counts().head(15)
    sns.barplot(y=top_pickups.index, x=top_pickups.values, color=PRIMARY_COLOR, ax=axes[0])
    axes[0].set_title("Top 15 Pickup Locations", fontweight="bold")
    sns.barplot(y=top_deliveries.index, x=top_deliveries.values, color=SECONDARY_COLOR, ax=axes[1])
    axes[1].set_title("Top 15 Delivery Locations", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "08_location_analysis.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    # 9. Target vs important features (distance, quote_signal * distance, market_index, weight)
    sample = train.sample(min(5000, len(train)), random_state=42).copy()
    sample["quote_x_dist"] = sample["quote_signal"] * sample["distance"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    sns.scatterplot(data=sample, x="distance", y="posted_rate", hue="equipment", alpha=0.45, s=18, ax=axes[0, 0])
    axes[0, 0].set_title("Posted Rate vs Distance by Equipment", fontweight="bold")
    sns.scatterplot(data=sample, x="quote_x_dist", y="posted_rate", color=PRIMARY_COLOR, alpha=0.45, s=18, ax=axes[0, 1])
    axes[0, 1].set_title("Posted Rate vs (quote_signal * distance)", fontweight="bold")
    sns.scatterplot(data=sample, x="market_index", y="rate_per_mile", color=SECONDARY_COLOR, alpha=0.45, s=18, ax=axes[1, 0])
    axes[1, 0].set_title("Rate per Mile vs Market Index", fontweight="bold")
    sns.scatterplot(data=sample, x="weight", y="rate_per_mile", color=ACCENT_COLOR, alpha=0.45, s=18, ax=axes[1, 1])
    axes[1, 1].set_title("Rate per Mile vs Weight", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "09_target_vs_features.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p)

    return saved_paths


def run_eda(logger: logging.Logger | None = None) -> dict[str, Any]:
    """Run complete EDA across train_test, validation, and december inputs."""
    log = logger or setup_logging("eda", "eda.log")
    ensure_directories([EDA_REPORTS_DIR])

    train_df = load_train_test()
    val_df = load_validation()
    dec_df = load_december_inputs()

    train_profile = analyze_dataset_profile(train_df, "train_test")
    val_profile = analyze_dataset_profile(val_df, "validation")
    dec_profile = analyze_dataset_profile(dec_df, "december_chart_inputs")

    # Detailed anomaly checks on train_test and validation
    train_dates = pd.to_datetime(train_df["date"])
    val_dates = pd.to_datetime(val_df["date"])
    dec_dates = pd.to_datetime(dec_df["date"])

    # Check city -> coordinate consistency
    pickup_coords = train_df.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique()
    delivery_coords = train_df.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique()

    # Check unseen categories in validation & december
    unseen_pickups_val = sorted(set(val_df["pickup"].dropna()) - set(train_df["pickup"].dropna()))
    unseen_deliveries_val = sorted(set(val_df["delivery"].dropna()) - set(train_df["delivery"].dropna()))
    unseen_equip_val = sorted(set(val_df["equipment"].dropna()) - set(train_df["equipment"].dropna()))

    # Route overlap
    train_routes = set(zip(train_df["pickup"], train_df["delivery"]))
    val_routes = set(zip(val_df["pickup"], val_df["delivery"]))
    unseen_routes_val = len(val_routes - train_routes)

    # Check haversine vs distance ratio
    haversine_train = _compute_haversine_km(
        train_df["pickup_lat"], train_df["pickup_lon"],
        train_df["delivery_lat"], train_df["delivery_lon"],
    )
    dist_ratio = (train_df["distance"] / haversine_train.replace(0, np.nan)).describe().to_dict()

    # Negative weights and outliers
    neg_weight_train = train_df[train_df["weight"] < 0]
    neg_weight_val = val_df[val_df["weight"] < 0]
    extreme_high_weight_train = train_df[train_df["weight"] > 80_000]
    extreme_high_weight_val = val_df[val_df["weight"] > 80_000]
    zero_or_neg_dist_train = train_df[train_df["distance"] <= 0]
    zero_or_neg_dist_val = val_df[val_df["distance"] <= 0]

    # Target summary and correlations
    target_stats = train_df["posted_rate"].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()
    num_summary_train = train_df.describe().round(4).to_dict()
    num_summary_val = val_df.describe().round(4).to_dict()

    # Correlations with posted_rate
    temp_train = train_df.copy()
    temp_train["quote_x_dist"] = temp_train["quote_signal"] * temp_train["distance"]
    temp_train["rate_per_mile"] = temp_train["posted_rate"] / temp_train["distance"].replace(0, np.nan)
    correlations = (
        temp_train.select_dtypes(include=[np.number])
        .corr()["posted_rate"]
        .sort_values(ascending=False)
        .round(5)
        .to_dict()
    )

    # Check if Lexington -> Fort Wayne exists in train_test
    lex_fw = train_df[(train_df["pickup"] == "Lexington") & (train_df["delivery"] == "Fort Wayne")]
    lex_fw_val = val_df[(val_df["pickup"] == "Lexington") & (val_df["delivery"] == "Fort Wayne")]

    # Day of week and month trends
    temp_train["month"] = train_dates.dt.month
    temp_train["dayofweek"] = train_dates.dt.dayofweek
    monthly_stats = (
        temp_train.groupby("month")[["posted_rate", "rate_per_mile", "market_index", "quote_signal"]]
        .mean()
        .round(4)
        .to_dict("index")
    )
    dow_stats = (
        temp_train.groupby("dayofweek")[["posted_rate", "rate_per_mile", "market_index"]]
        .mean()
        .round(4)
        .to_dict("index")
    )

    chart_paths = _save_eda_charts(train_df, val_df, EDA_REPORTS_DIR)

    findings = {
        "train_profile": train_profile,
        "validation_profile": val_profile,
        "december_profile": dec_profile,
        "target_stats": {k: round(float(v), 4) for k, v in target_stats.items()},
        "correlations_with_posted_rate": correlations,
        "anomalies": {
            "train_negative_weights": int(len(neg_weight_train)),
            "train_negative_weight_min": float(neg_weight_train["weight"].min()) if len(neg_weight_train) else None,
            "val_negative_weights": int(len(neg_weight_val)),
            "val_negative_weight_min": float(neg_weight_val["weight"].min()) if len(neg_weight_val) else None,
            "train_weight_over_80k": int(len(extreme_high_weight_train)),
            "val_weight_over_80k": int(len(extreme_high_weight_val)),
            "train_nonpositive_distance": int(len(zero_or_neg_dist_train)),
            "val_nonpositive_distance": int(len(zero_or_neg_dist_val)),
            "train_pickup_coord_multiplicity_max": int(pickup_coords.max().max()),
            "train_delivery_coord_multiplicity_max": int(delivery_coords.max().max()),
        },
        "generalization_checks": {
            "unseen_pickups_in_val": unseen_pickups_val,
            "unseen_deliveries_in_val": unseen_deliveries_val,
            "unseen_equipment_in_val": unseen_equip_val,
            "train_unique_routes": len(train_routes),
            "val_unique_routes": len(val_routes),
            "unseen_routes_in_val": unseen_routes_val,
            "lexington_fort_wayne_train_count": int(len(lex_fw)),
            "lexington_fort_wayne_val_count": int(len(lex_fw_val)),
            "distance_to_haversine_ratio": {k: round(float(v), 4) for k, v in dist_ratio.items()},
        },
        "monthly_stats": monthly_stats,
        "dayofweek_stats": dow_stats,
        "numeric_summary_train": num_summary_train,
        "numeric_summary_val": num_summary_val,
        "chart_paths": [str(p) for p in chart_paths],
    }

    save_json(findings, EDA_REPORTS_DIR / "eda_findings.json")
    _write_eda_summary(findings, EDA_SUMMARY_PATH)
    log.info("EDA complete. Summary saved to %s and %d charts saved to %s", EDA_SUMMARY_PATH, len(chart_paths), EDA_REPORTS_DIR)
    return findings


def _write_eda_summary(findings: dict[str, Any], output_path: Path) -> None:
    """Write human-readable EDA markdown summary using real computed figures."""
    tp = findings["train_profile"]
    vp = findings["validation_profile"]
    dp = findings["december_profile"]
    anom = findings["anomalies"]
    gen = findings["generalization_checks"]
    ts = findings["target_stats"]
    corrs = findings["correlations_with_posted_rate"]

    lines = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "## 1. Dataset Overview",
        f"- **Development (`train_test.csv`)**: {tp['rows']:,} rows x {tp['columns']} columns | Date range: `{tp['date_min']}` to `{tp['date_max']}` ({tp['unique_dates']} days) | Target: `posted_rate`",
        f"- **Validation (`validation.csv`)**: {vp['rows']:,} rows x {vp['columns']} columns | Date range: `{vp['date_min']}` to `{vp['date_max']}` ({vp['unique_dates']} days) | Unlabeled",
        f"- **December Inputs (`december_chart_inputs.csv`)**: {dp['rows']:,} rows x {dp['columns']} columns | Date range: `{dp['date_min']}` to `{dp['date_max']}` ({dp['unique_dates']} days) | Fixed route: Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb",
        "",
        "## 2. Missing Values & Data Quality Issues",
        "### Missing Values",
    ]
    for col, cnt in tp["missing_counts"].items():
        if cnt > 0 or vp["missing_counts"].get(col, 0) > 0:
            lines.append(
                f"- `{col}`: Train/Test missing = **{cnt}** ({tp['missing_pct'][col]:.3f}%), "
                f"Validation missing = **{vp['missing_counts'].get(col, 0)}** ({vp['missing_pct'].get(col, 0.0):.3f}%)"
            )

    lines.extend([
        "",
        "### Suspicious Records & Anomalies",
        f"- **Negative weights**: Train/Test = **{anom['train_negative_weights']}** (min = {anom['train_negative_weight_min']}), Validation = **{anom['val_negative_weights']}** (min = {anom['val_negative_weight_min']})",
        f"- **Extreme high weights (> 80,000 lb)**: Train/Test = **{anom['train_weight_over_80k']}**, Validation = **{anom['val_weight_over_80k']}**",
        f"- **Non-positive distance (<= 0)**: Train/Test = **{anom['train_nonpositive_distance']}**, Validation = **{anom['val_nonpositive_distance']}**",
        f"- **Exact duplicate rows**: Train/Test = **{tp['exact_duplicate_rows']}**, Validation = **{vp['exact_duplicate_rows']}**",
        f"- **Duplicate `load_id`s**: Train/Test = **{tp['duplicate_load_id']}**, Validation = **{vp['duplicate_load_id']}**",
        f"- **City coordinate consistency**: Max unique (lat, lon) per pickup city = **{anom['train_pickup_coord_multiplicity_max']}**, per delivery city = **{anom['train_delivery_coord_multiplicity_max']}**",
        "",
        "## 3. Target (`posted_rate`) Statistics",
        f"- Mean: **\\${ts['mean']:,.2f}** | Std: **\\${ts['std']:,.2f}** | Min: **\\${ts['min']:,.2f}** | Max: **\\${ts['max']:,.2f}**",
        f"- Median (50%): **\\${ts['50%']:,.2f}** | IQR (25%–75%): **\\${ts['25%']:,.2f}** – **\\${ts['75%']:,.2f}** | 1%–99%: **\\${ts['1%']:,.2f}** – **\\${ts['99%']:,.2f}**",
        "",
        "## 4. Correlations with `posted_rate`",
    ])
    for k, v in corrs.items():
        if k != "posted_rate":
            lines.append(f"- `{k}`: **{v:.5f}**")

    lines.extend([
        "",
        "## 5. Generalization & Temporal Structure",
        f"- **Unique pickup cities**: Train = {tp['unique_pickup']}, Validation = {vp['unique_pickup']} (unseen in val: {len(gen['unseen_pickups_in_val'])})",
        f"- **Unique delivery cities**: Train = {tp['unique_delivery']}, Validation = {vp['unique_delivery']} (unseen in val: {len(gen['unseen_deliveries_in_val'])})",
        f"- **Unique equipment types**: Train = {tp['unique_equipment']}, Validation = {vp['unique_equipment']} (unseen in val: {len(gen['unseen_equipment_in_val'])})",
        f"- **Unique origin-destination routes**: Train = {gen['train_unique_routes']:,}, Validation = {gen['val_unique_routes']:,} (unseen routes in val: {gen['unseen_routes_in_val']:,})",
        f"- **Lexington -> Fort Wayne historical rows**: Train = {gen['lexington_fort_wayne_train_count']}, Validation = {gen['lexington_fort_wayne_val_count']}",
        f"- **Temporal split insight**: Train/Test spans `{tp['date_min']}` to `{tp['date_max']}`, while Validation spans `{vp['date_min']}` to `{vp['date_max']}`, and December inputs span `{dp['date_min']}` to `{dp['date_max']}`. Therefore, **chronological time-based splitting** (training on earlier months, validating on later months) directly mirrors the true forecasting task.",
        "",
        "## 6. Schema Difference for December 2025 Inputs",
        "- `december_chart_inputs.csv` provides only 6 input columns: `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`.",
        "- It omits `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.",
        "- Coordinates can be mapped deterministically from the city lookup table, while `market_index` and `quote_signal` are unavailable for December 2025 and require either a dedicated feature-compatible model or legitimate out-of-sample forecasting/imputation.",
        "",
        "## 7. Generated EDA Charts",
    ])
    for p in findings["chart_paths"]:
        lines.append(f"- `{p}`")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_eda()
