# Model Comparison Report (Rolling Chronological CV: Months 7–10)

Validation uses expanding-window chronological folds (`M1–6 -> M7`, `M1–7 -> M8`, `M1–8 -> M9`, `M1–9 -> M10`) to match the future Nov–Dec 2025 evaluation horizon without temporal leakage.

## Benchmark Results

| Model | Mean MAE ($) | Std MAE ($) | Median AE ($) | RMSE ($) | R² | MAPE (%) | Fold MAEs (M7..M10) |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned: depth=6, lr=0.04, iter=450, child=20) | 101.43 | 10.27 | 32.15 | 626.51 | 0.8273 | 4.39% | [118.55, 91.89, 95.55, 99.75] |
| XGBRegressor (RPM, L1) | 101.56 | 10.15 | 32.35 | 626.46 | 0.8273 | 4.39% | [118.5, 92.11, 95.86, 99.75] |
| XGBoost (tuned: depth=7, lr=0.03, iter=500, child=30) | 101.60 | 10.24 | 32.37 | 626.45 | 0.8273 | 4.39% | [118.7, 92.2, 95.69, 99.79] |
| GradientBoostingRegressor (RPM, L1) | 102.49 | 8.91 | 32.87 | 626.54 | 0.8273 | 4.44% | [117.6, 95.4, 96.67, 100.28] |
| HistGradientBoosting (RPM, L1) | 102.59 | 8.86 | 33.06 | 626.49 | 0.8273 | 4.44% | [117.61, 95.31, 97.05, 100.4] |
| HistGB (tuned: depth=8, leaf=40, lr=0.04, iter=450) | 102.61 | 8.89 | 33.03 | 626.53 | 0.8273 | 4.44% | [117.72, 95.63, 96.75, 100.36] |
| HistGB (tuned: depth=6, leaf=25, lr=0.05, iter=400) | 102.65 | 8.75 | 33.19 | 626.52 | 0.8273 | 4.44% | [117.52, 95.64, 97.09, 100.37] |
| Ridge (Rate-per-Mile) | 111.45 | 3.91 | 39.83 | 626.83 | 0.8271 | 4.91% | [114.74, 114.97, 105.32, 110.78] |
| RandomForestRegressor (RPM) | 116.83 | 2.93 | 40.43 | 628.79 | 0.8260 | 5.15% | [121.31, 117.11, 113.25, 115.65] |
| ExtraTreesRegressor (RPM) | 118.21 | 3.55 | 40.71 | 628.08 | 0.8264 | 5.18% | [123.4, 118.56, 113.43, 117.43] |
| LinearRegression (Baseline) | 137.38 | 1.31 | 70.08 | 630.31 | 0.8252 | 7.60% | [139.35, 137.8, 136.19, 136.19] |

## Metric Definitions
- **MAE (Mean Absolute Error)**: Average dollar error per load; directly aligns with carrier/broker pricing error.
- **Median AE**: Robust typical error unaffected by the ~1.4% extreme target outliers.
- **RMSE (Root Mean Squared Error)**: Penalizes large errors quadratically.
- **R²**: Proportion of total freight rate variance explained.
- **MAPE (%)**: Mean absolute percentage error relative to posted rate.

## Selected Final Model: `XGBoost (tuned: depth=6, lr=0.04, iter=450, child=20)`
- **Rolling CV Mean MAE**: \$101.43 (±\$10.27)
- **Rolling CV Median AE**: \$32.15
- **Rolling CV RMSE**: \$626.51
- **Rolling CV R²**: 0.8273

## Unseen-City Generalization Check (8 Held-Out Cities)
- **Held-out cities**: Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, Washington
- **Seen-city training rows**: 35,438 | **Unseen-city eval rows**: 12,562
- **Unseen-city MAE**: \$113.98 | **Median AE**: \$47.41 | **R²**: 0.8712
