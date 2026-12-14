# Final Independent Audit Report — Spotter Freight Rate Prediction

**Audit Date:** 2026-12-14  
**Auditor Role:** Principal Machine Learning Engineer / Independent Technical Reviewer  
**Project Root:** `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction`  
**Final Decision:** **A. READY FOR SUBMISSION**

---

## Executive Audit Summary

| # | Audit Area | Status | Key Outcome |
|---|---|---|---|
| 1 | Source Code Audit | **PASS** | Clean modular architecture across `main.py`, `src/*.py`, `tests/*.py`, `score.py` (original unmodified); 1 edge-case distance cleaning guard hardened in `src/modeling.py`. |
| 2 | Data Leakage Audit | **PASS** | Zero target, validation, or temporal leakage verified across preprocessing, feature engineering, CV folds, and coordinate lookup. |
| 3 | Data Quality & Feature Audit | **PASS** | Negative-weight sign-flip (`abs(weight)`), missing-value flags/imputation, unseen-city spatial features, and exclusion of drifting `quote_signal` & `market_index` verified empirically. |
| 4 | Model Performance Verification | **PASS** | All CV folds, Sep–Oct holdout, and RMSE/residual breakdown reproduced bit-for-bit (`Mean CV MAE = $101.43`, `MedAE = $32.15`, `RMSE = $626.51`, `R² = 0.8273`). |
| 5 | Validation Prediction Verification | **PASS** | 12,000 rows, exact `load_id,predicted_rate` schema, `max_abs_diff = 0.0` vs `final_model.joblib` inference. |
| 6 | December Prediction Verification | **PASS** | 31 rows (`2025-12-01`..`2025-12-31`), fixed route inputs intact, `max_abs_diff = 0.0` vs `final_model.joblib`, raw `december-chart-inputs.csv` untouched. |
| 7 | Official Scorer Results | **PASS** | `score.py` exited 0 using exact README command; validated 12,000 + 31 rows and generated `scorer_results/candidate_december.png`. |
| 8 | PDF, README, Requirements & Loom Audit | **PASS** | Fixed duplicate lines in `requirements.txt`; verified PDF (6 pages, accurate metrics & charts), README CLI commands, and Loom script accuracy. |
| 9 | Automated & Isolated E2E Tests | **PASS** | `pytest tests/ -v`: **10/10 passed in 6.78s** post-fix; isolated E2E predictions match submitted CSVs byte-for-byte. |
| 10 | GitHub Security & Submission Readiness | **WARNING** | Zero secrets/tokens found; `.gitignore` valid; local commit ready. Non-blocking warning: root original CSVs and hardlinked `data/*.csv` copies are both tracked (~15 MB total repo). |

---

## 1. Source Code Audit — **PASS**

Inspected every Python source, test, and configuration file:
- **Orchestration & Config**: `main.py`, `src/config.py`, `src/utils.py`, `src/data_loader.py`, `src/data_validation.py`.
- **Pipeline Modules**: `src/eda.py`, `src/preprocessing.py`, `src/feature_engineering.py`, `src/modeling.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`, `src/december_predict.py`, `src/verify_outputs.py`, `src/generate_report.py`.
- **Official Scorer & Tests**: `score.py` (163 lines, completely untouched), `tests/test_data.py`, `tests/test_preprocessing.py`, `tests/test_predictions.py`, `tests/test_scorer_outputs.py`.
- **Finding**: Identified and hardened one defensive distance-cleaning inconsistency in `src/modeling.py` (detailed in Section 11). All module entrypoints and serialization paths (`models/trained/final_model.joblib`) load cleanly in fresh Python processes.

---

## 2. Data Leakage Audit — **PASS**

Verified all 10 leakage checkpoints:
1. **Target excluded from features**: `src/train.py` drops `posted_rate` before passing `X` to `FreightRateModel`; `src/feature_engineering.py` explicitly selects only the 22 engineered numeric columns + `equipment`, and `ColumnTransformer(..., remainder="drop")` discards all extra columns (`load_id`, `quote_signal`, `market_index`, `posted_rate`).
2. **No `posted_rate` leakage**: Confirmed `posted_rate` is never referenced inside `preprocessing.py` or `feature_engineering.py`.
3. **`rate_per_mile` calculation**: `target = y_arr / dist` in `fit()` and `preds = raw_pred * dist` in `predict()` use strictly positive cleaned distances (`>= 1.0`, actual dataset min `70.0` mi).
4. **Fold-isolated fitting**: `CityCoordinateMapper`, `FreightDataCleaner`, `SimpleImputer(strategy="median")`, and `OneHotEncoder(handle_unknown="ignore")` are wrapped inside `self.feature_pipeline_`, fitted exclusively on training folds (`fit_transform(X_tr)`), and applied read-only (`transform(X_va)`) to validation folds.
5. **No validation leakage**: `validation.csv` (unlabeled, Nov–Dec 2025) is never read during EDA city-lookup fitting, training, CV, or tuning.
6. **Chronological fold ordering**: Expanding folds validate `M7` on `M1–6`, `M8` on `M1–7`, `M9` on `M1–8`, and `M10` on `M1–9` — zero future-to-past date leakage.
7. **Model selection & tuning**: All 11 model/hyperparameter evaluations run exclusively on `train_test.csv` (`M1–10`).
8. **`src/evaluate.py` holdout independence**: Uses `clone(self.estimator)` inside a fresh `FreightRateModel` fit on `M1–8` before scoring `M9–10`, never evaluating the 48k-fit `final_model.joblib` on its own training rows as holdout metrics.

---

## 3. Data Quality & Feature Audit — **PASS**

Verified against raw datasets (`train_test.csv`: 48,000 rows; `validation.csv`: 12,000 rows; `december-chart-inputs.csv`: 31 rows):
- **Negative weights**: 292 rows in `train_test.csv` and 145 rows in `validation.csv` (min `-47,500.0`). Validated earlier on M9–10 negative-weight rows that `abs(weight)` cut MAE from `\$115.65` to `\$96.70` (-16.4%) vs treating as `NaN`; `weight_was_negative` flag preserves provenance.
- **Missing values**: `weight` missing in 300 train rows (0.625%) and 165 validation rows (1.375%) -> flagged (`weight_was_missing`) and median-imputed. `market_index` missing in 374 train / 249 val rows.
- **Unseen cities**: Validation has 72 cities vs 64 in train (8 unseen cities, 736 unseen routes). `CityCoordinateMapper` uses exact coordinates when present (all 72 validation cities) and fills missing coordinates deterministically by city name for `december_chart_inputs.csv`. Spatial features (`haversine_miles`, `circuity`, `bearing_sin/cos`, `abs_dlat/dlon`, `inv_distance`, `log_distance`) generalize across unseen cities without overfitting city names.
- **Exclusion of `quote_signal` and `market_index`**: Supported by quantitative evidence — `quote_signal` inverts correlation sign across months (`r ≈ +0.47` in M1–3/6/9 vs `r ≈ -0.46` in M4–5/7/10 vs noise `r = -0.014` in M8 and Val M11–12), `market_index` shifts downward in Fall (`0.89–0.96`), degrading chronological CV MAE (`\$136.15` vs `\$102.88`), and neither column exists in `december_chart_inputs.csv`.
- **Finite feature checks**: `FreightFeatureEngineer.transform()` asserts `np.isfinite` across all 22 numeric features.

---

## 4. Model Performance Verification & RMSE Investigation — **PASS**

Independently reproduced all metrics from `data/train_test.csv` using `FreightRateModel` with `XGBRegressor` (`objective="reg:absoluteerror"`, `max_depth=6`, `learning_rate=0.04`, `n_estimators=450`, `min_child_weight=20`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=3.0`, `random_state=42`):

- **4-Fold Expanding Chronological CV (Independently Reproduced)**:
  - Fold `M07` (`n_val=4,912`): MAE `\$118.5514` | MedAE `\$45.9804` | RMSE `\$631.9729` | R² `0.8236` | MAPE `4.7227%`
  - Fold `M08` (`n_val=4,759`): MAE `\$91.8872` | MedAE `\$27.2043` | RMSE `\$613.6072` | R² `0.8269` | MAPE `4.2196%`
  - Fold `M09` (`n_val=4,670`): MAE `\$95.5461` | MedAE `\$28.3982` | RMSE `\$612.9793` | R² `0.8381` | MAPE `3.9273%`
  - Fold `M10` (`n_val=4,853`): MAE `\$99.7530` | MedAE `\$27.0342` | RMSE `\$647.4666` | R² `0.8206` | MAPE `4.6707%`
  - **Mean CV**: MAE **`\$101.4344`** (±`\$10.2669`) | MedAE **`\$32.1543`** | RMSE **`\$626.5065`** | R² **`0.8273`** (exact match to `model_metadata.json`).
- **8-City Unseen Holdout Split** (`n_seen_train=35,438`, `n_unseen_val=12,562`): MAE `\$113.98`, MedAE `\$47.41`, RMSE `\$535.43`, R² `0.8712`.
- **Root Cause Analysis of High RMSE (`\$626.51`) vs Low MAE (`\$101.43`) / MedAE (`\$32.15`)**:
  - Audited all `9,523` Sep–Oct holdout loads:
    - **Normal loads (`actual_rpm in [1.2, 4.0]`, `9,379` rows = `98.49%`)**: **MAE = `\$41.99`**, **MedAE = `\$27.40`**, **RMSE = `\$62.24`**, **R² = `0.9980`**.
    - **Extreme target outliers (`actual_rpm < 1.2` or `> 4.0`, `144` rows = `1.51%`)**: Account for **99.04% of total squared error** and **57.81% of total absolute error** (e.g., `TR-040097` posted at `\$20,132.37` = `\$11.44/mi` vs model prediction `\$3,907.54` = `\$2.22/mi`).
    - **Model Stability Confirmed**: Predicted rate-per-mile across all 9,523 holdout loads stays tightly bounded between **`\$1.666/mi` and `\$3.375/mi`** (median `\$2.147/mi`), confirming zero model instability and validating the L1 (`reg:absoluteerror`) objective choice.

---

## 5. Validation Prediction Verification — **PASS**

Verified [validation_predictions.csv](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/validation_predictions.csv):
- **Row count & schema**: Exactly `12,000` rows, exact columns `["load_id", "predicted_rate"]`.
- **ID integrity**: Exact 1:1 order and set match with `data/validation_predictions_template.csv` and `data/validation.csv`; 0 missing, 0 duplicates.
- **Value validity**: 0 NaN, 0 infinite, strictly positive (`min = \$188.29`, `median = \$2,034.82`, `mean = \$2,356.19`, `max = \$6,839.00`).
- **Model provenance**: Independent re-inference using `models/trained/final_model.joblib` matched `validation_predictions.csv` with `max_abs_diff = 0.0`.

---

## 6. December Prediction Verification — **PASS**

Verified [data/december_chart_inputs.csv](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/data/december_chart_inputs.csv):
- **Row count & dates**: Exactly `31` rows covering every day `2025-12-01` through `2025-12-31`, 0 missing/duplicate dates.
- **Fixed inputs preserved**: `Lexington`, `Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb across all 31 rows.
- **Value validity & provenance**: Strictly positive finite predictions (`min = \$810.57`, `median = \$822.37`, `mean = \$819.95`, `max = \$829.66`); independent re-inference with `final_model.joblib` matched with `max_abs_diff = 0.0`.
- **Original input untouched**: Raw [december-chart-inputs.csv](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/december-chart-inputs.csv) has all 31 `predicted_rate` cells empty/NaN.

---

## 7. Official Scorer Results — **PASS**

Executed exact README command:
```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Observed output (exit code `0`):
- `Validated 12,000 final predictions.`
- `Validated 31 fixed December predictions.`
- `Created chart: scorer_results/candidate_december.png`

---

## 8. PDF Report, README, Requirements & Loom Script Audit — **PASS**

- **PDF Report** ([reports/spotter_assessment_report.pdf](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/spotter_assessment_report.pdf)): Inspected all 6 rendered pages; title, problem statement, dataset counts, chronological & 8-city splits, all CV/holdout metrics, XGBoost config, embedded EDA/diagnostic charts, `candidate_december.png`, and limitations match verified project outputs with clean formatting.
- **README** ([README.md](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/README.md)): Verified every documented CLI command (`main.py --stage all`, `src.eda`, `src.train`, `src.evaluate`, `src.predict`, `src.december_predict`, `src.verify_outputs`, `score.py`, `src.generate_report`, `pytest tests/ -v`) matches actual code.
- **Requirements** ([requirements.txt](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/requirements.txt)): Cleaned duplicate lines discovered during audit; AST scan of all `.py` files confirmed all third-party imports (`joblib`, `matplotlib`, `numpy`, `pandas`, `reportlab`, `seaborn`, `sklearn`, `xgboost`, plus `pytest`) are covered while preserving official Spotter bounds.
- **Loom Script** ([reports/loom_presentation_script.md](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/loom_presentation_script.md)): Matches implemented pipeline, findings, and metrics accurately (~2m40s speaking length).

---

## 9. Automated & Isolated End-to-End Tests — **PASS**

Executed post-fix:
- `python -m pytest tests/ -v`: **10 passed in 6.78s** (`test_data.py` [3], `test_predictions.py` [3], `test_preprocessing.py` [3], `test_scorer_outputs.py` [1]).
- `python -m src.verify_outputs`: **VERIFIED** 12,000 validation rows, 31 December rows, unmodified original `december-chart-inputs.csv`.
- **Isolated E2E reproducibility**: Running `generate_validation_predictions()` and `generate_december_predictions()` to `/tmp/audit_*` produced **exact byte-for-byte identical files** to `validation_predictions.csv` and `data/december_chart_inputs.csv`.

---

## 10. GitHub Security & Submission Readiness — **WARNING**

- **Secrets & credentials scan**: `git grep` across all tracked files confirmed **0 secrets/tokens/keys**; `.gitignore` excludes `.venv/`, `__pycache__/`, `.DS_Store`, `.env`, `logs/*.log`, and temporary files.
- **Large files**: Largest tracked files are `data/train_test.csv` (5.7 MB), `models/trained/final_model.joblib` (1.8 MB), `data/validation.csv` (1.3 MB), and `reports/spotter_assessment_report.pdf` (1.0 MB) — all well below GitHub's 100 MB file limit.
- **Non-blocking `WARNING`**: Both root original CSVs (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`) and their hardlinked `data/*.csv` copies are tracked in Git (~7 MB extra repo footprint, ~15 MB total). Kept unchanged locally to preserve original assessment files.

---

## 11. Confirmed Issues & Fixes Applied

1. **Duplicate lines in `requirements.txt` (Fixed — PASS)**:
   - *Problem*: Lines 1–2 and 19–29 duplicated the header comment and 8 package entries.
   - *Fix*: Deduplicated [requirements.txt](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/requirements.txt) while preserving exact official version bounds.
2. **Distance fallback consistency in `src/modeling.py` (Fixed — PASS)**:
   - *Problem*: `FreightRateModel.fit()`/`predict()` clipped raw `X["distance"]` at `1.0` instead of reusing `FreightDataCleaner.distance_median_` for potential `NaN`/`<= 0` inputs.
   - *Fix*: Added `_clean_distance_array()` in [src/modeling.py](file:///Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/src/modeling.py) matching `FreightDataCleaner`; verified 0.0 prediction diff on real datasets and re-ran full pytest, scorer, and isolated E2E checks.

---

## 12. Remaining Manual Submission Tasks

1. Create a GitHub repository and push local branch `main` (after committing the audit fixes/report):
   ```bash
   git remote add origin https://github.com/<your-username>/Spotter_Freight_Rate_Prediction.git
   git push -u origin main
   ```
2. Record a 2–3 minute camera-on Loom walkthrough using `reports/loom_presentation_script.md`.
3. Submit to Spotter: GitHub repo URL, `validation_predictions.csv`, `reports/spotter_assessment_report.pdf`, and Loom link.

---

## FINAL DECISION: **A. READY FOR SUBMISSION**

Every technical, statistical, leakage, reproducibility, scorer, documentation, and test check passed independently after the final edits. No blocking defects or submission risks remain.
