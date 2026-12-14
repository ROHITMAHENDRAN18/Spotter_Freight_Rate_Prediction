# Spotter Freight Rate Prediction Challenge

End-to-end Machine Learning solution for predicting spot truckload freight rates (`posted_rate`) across US lanes for Spotter's ML Engineer Hiring Assessment.

## Overview & Business Problem

Spot freight pricing fluctuates across lane distance, geography, equipment type (`Dry Van`, `Reefer`, `Flatbed`), load weight, and weekly capacity cycles. Using 48,000 labeled historical loads (`Jan–Oct 2025`), this project builds a reproducible, leakage-free regression pipeline to:

1. Predict `posted_rate` for **12,000 future validation loads** (`Nov–Dec 2025`, `validation_predictions.csv`).
2. Forecast **31 daily rates for December 2025** (`2025-12-01` to `2025-12-31`) on a fixed corridor (`Lexington -> Fort Wayne`, 360 miles, `Dry Van`, 32,000 lb) in `data/december_chart_inputs.csv`.
3. Pass all structural checks in Spotter's official `score.py` and generate `scorer_results/candidate_december.png`.

### Key Analytical Findings
- **Temporal Separation & Unseen Cities**: `train_test.csv` spans `2025-01-01` to `2025-10-31` (64 cities), while `validation.csv` spans `2025-11-01` to `2025-12-31` (72 cities, including **8 unseen cities** and **736 unseen routes**).
- **Negative Weight Sign-Flip**: 292 training rows and 145 validation rows contain negative weights (down to `-47,500` lb). Out-of-time evaluation proved `abs(weight)` cuts MAE on those loads by 16.4% (`$115.65 -> $96.70`), so we recover `abs(weight)` alongside explicit `weight_was_negative` and `weight_was_missing` flags.
- **`quote_signal` Drift & `market_index` Shift**: `quote_signal` flips correlation across months (`r ≈ +0.47` in M1–3/6/9, `r ≈ -0.46` in M4–5/7/10, and uncorrelated noise `r = -0.014` in M8 and Validation M11–12). `market_index` shifts downward in Fall (`0.89–0.96`), degrading out-of-time MAE (`$136.15` vs `$102.88`). Dropping both prevents drift and unifies the schema with `december_chart_inputs.csv`.
- **Rate-per-Mile Target Formulation**: Predicting `posted_rate / distance` with an L1 (`reg:absoluteerror`) objective and multiplying by `distance` at inference scales cleanly across 70–3,440 mile hauls and stays robust to ~1.4% extreme target outliers.

### Model Performance Summary
- **Selected Model**: `XGBRegressor` (Rate-per-Mile, `objective="reg:absoluteerror"`, `max_depth=6`, `learning_rate=0.04`, `n_estimators=450`, `min_child_weight=20`)
- **4-Fold Expanding Chronological CV (Months 7–10)**: Mean MAE = **\$101.43** (±\$10.27) | Median AE = **\$32.15** | RMSE = **\$626.51** | R² = **0.8273** | MAPE = **4.39%**
- **Sep–Oct Out-of-Time Holdout**: MAE = **\$98.02** | Median AE = **\$28.00** | R² = **0.8291**
- **8-City Unseen Holdout Split**: MAE = **\$113.98** | Median AE = **\$47.41** | R² = **0.8712**

## Technology Stack
- **Language**: Python 3.12
- **Data & ML**: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `scipy`, `joblib`
- **Visualization & Reporting**: `matplotlib`, `seaborn`, `reportlab`
- **Testing**: `pytest`

## Project Structure

```text
Spotter_Freight_Rate_Prediction/
├── data/
│   ├── train_test.csv                      # 48,000 labeled development loads
│   ├── validation.csv                      # 12,000 unlabeled validation loads
│   ├── validation_predictions_template.csv # 12,000-row submission template
│   └── december_chart_inputs.csv           # Completed 31-row December forecast
├── src/
│   ├── config.py                           # Paths, constants, seed=42
│   ├── data_loader.py                      # Dataset loaders with fallback paths
│   ├── data_validation.py                  # Schema and submission integrity checks
│   ├── eda.py                              # EDA analysis, JSON/MD summary, 9 charts
│   ├── preprocessing.py                    # CityCoordinateMapper, FreightDataCleaner, ColumnTransformer
│   ├── feature_engineering.py              # Spatial geometry, load intensity, calendar features
│   ├── modeling.py                         # FreightRateModel sklearn wrapper
│   ├── train.py                            # Chronological CV, tuning, unseen-city check, model save
│   ├── evaluate.py                         # Reload verification and diagnostic charts
│   ├── predict.py                          # Generate validation_predictions.csv
│   ├── december_predict.py                 # Generate data/december_chart_inputs.csv
│   ├── verify_outputs.py                   # Standalone deliverable verification script
│   ├── generate_report.py                  # Build reports/spotter_assessment_report.pdf
│   └── utils.py                            # Logging, JSON I/O, regression metrics
├── models/
│   ├── trained/final_model.joblib          # Serialized production pipeline
│   └── metadata/model_metadata.json        # Selected config, features, CV metrics
├── reports/
│   ├── eda/                                # 9 EDA plots + eda_findings.json
│   ├── figures/                            # Holdout diagnostics + model comparison chart
│   ├── metrics/                            # model_comparison.csv/.md, evaluation_summary.json, pytest_report.txt
│   ├── eda_summary.md                      # Narrative EDA findings
│   ├── spotter_assessment_report.pdf       # Final PDF report
│   └── loom_presentation_script.md         # 2–3 minute camera-on Loom script
├── scorer_results/
│   └── candidate_december.png              # Generated by official score.py
├── tests/                                  # Pytest suite (data, preprocessing, predictions, scorer)
├── main.py                                 # Unified pipeline CLI
├── score.py                                # Official Spotter validator & chart script
├── validation_predictions.csv              # Final 12,000-row submission file
├── requirements.txt                        # Reproducible dependencies
├── PROJECT_STATUS.md                       # Progress & audit log
└── README.md
```

## Setup & Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Pipeline

Run the complete end-to-end pipeline (EDA -> training -> evaluation -> validation predictions -> December predictions):

```bash
python main.py --stage all
```

Or execute individual stages:

```bash
# 1. Exploratory Data Analysis (generates reports/eda_summary.md and reports/eda/*.png)
python -m src.eda

# 2. Train, benchmark, tune, and save final model (models/trained/final_model.joblib)
python -m src.train

# 3. Verify saved model reload and generate diagnostic charts
python -m src.evaluate

# 4. Generate 12,000 validation predictions (validation_predictions.csv)
python -m src.predict

# 5. Generate 31 December 2025 predictions (data/december_chart_inputs.csv)
python -m src.december_predict

# 6. Verify deliverables independently
python -m src.verify_outputs

# 7. Run Spotter's official scorer (creates scorer_results/candidate_december.png)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 8. Build the PDF report (reports/spotter_assessment_report.pdf)
python -m src.generate_report
```

## Automated Testing

```bash
python -m pytest tests/ -v
```

## Key Output Deliverables
- `validation_predictions.csv` — 12,000 predicted freight rates matching `validation_predictions_template.csv`
- `data/december_chart_inputs.csv` — 31 predicted rates for Dec 1–31, 2025 (`december-chart-inputs.csv` original preserved untouched)
- `scorer_results/candidate_december.png` — Official December forecast chart generated by `score.py`
- `reports/spotter_assessment_report.pdf` — Complete technical assessment report
- `reports/loom_presentation_script.md` — 2–3 minute Loom walkthrough script
