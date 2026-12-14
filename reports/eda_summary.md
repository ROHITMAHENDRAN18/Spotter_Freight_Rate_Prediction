# Exploratory Data Analysis (EDA) Summary

## 1. Dataset Overview
- **Development (`train_test.csv`)**: 48,000 rows x 14 columns | Date range: `2025-01-01` to `2025-10-31` (304 days) | Target: `posted_rate`
- **Validation (`validation.csv`)**: 12,000 rows x 13 columns | Date range: `2025-11-01` to `2025-12-31` (61 days) | Unlabeled
- **December Inputs (`december_chart_inputs.csv`)**: 31 rows x 7 columns | Date range: `2025-12-01` to `2025-12-31` (31 days) | Fixed route: Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb

## 2. Missing Values & Data Quality Issues
### Missing Values
- `weight`: Train/Test missing = **300** (0.625%), Validation missing = **165** (1.375%)
- `market_index`: Train/Test missing = **374** (0.779%), Validation missing = **249** (2.075%)

### Suspicious Records & Anomalies
- **Negative weights**: Train/Test = **292** (min = -47500.0), Validation = **145** (min = -47500.0)
- **Extreme high weights (> 80,000 lb)**: Train/Test = **0**, Validation = **0**
- **Non-positive distance (<= 0)**: Train/Test = **0**, Validation = **0**
- **Exact duplicate rows**: Train/Test = **0**, Validation = **0**
- **Duplicate `load_id`s**: Train/Test = **0**, Validation = **0**
- **City coordinate consistency**: Max unique (lat, lon) per pickup city = **1**, per delivery city = **1**

## 3. Target (`posted_rate`) Statistics
- Mean: **\$2,373.98** | Std: **\$1,486.49** | Min: **\$57.22** | Max: **\$25,533.00**
- Median (50%): **\$2,030.76** | IQR (25%–75%): **\$1,251.56** – **\$3,330.75** | 1%–99%: **\$327.17** – **\$5,972.83**

## 4. Correlations with `posted_rate`
- `distance`: **0.90852**
- `quote_x_dist`: **0.89869**
- `weight`: **0.03484**
- `market_index`: **0.03417**
- `rate_per_mile`: **0.00315**
- `quote_signal`: **-0.03986**
- `pickup_lat`: **-0.09087**
- `delivery_lat`: **-0.09197**
- `pickup_lon`: **-0.25506**
- `delivery_lon`: **-0.25709**

## 5. Generalization & Temporal Structure
- **Unique pickup cities**: Train = 64, Validation = 72 (unseen in val: 8)
- **Unique delivery cities**: Train = 64, Validation = 72 (unseen in val: 8)
- **Unique equipment types**: Train = 3, Validation = 3 (unseen in val: 0)
- **Unique origin-destination routes**: Train = 4,014, Validation = 4,214 (unseen routes in val: 736)
- **Lexington -> Fort Wayne historical rows**: Train = 32, Validation = 12
- **Temporal split insight**: Train/Test spans `2025-01-01` to `2025-10-31`, while Validation spans `2025-11-01` to `2025-12-31`, and December inputs span `2025-12-01` to `2025-12-31`. Therefore, **chronological time-based splitting** (training on earlier months, validating on later months) directly mirrors the true forecasting task.

## 6. Schema Difference for December 2025 Inputs
- `december_chart_inputs.csv` provides only 6 input columns: `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`.
- It omits `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.
- Coordinates can be mapped deterministically from the city lookup table, while `market_index` and `quote_signal` are unavailable for December 2025 and require either a dedicated feature-compatible model or legitimate out-of-sample forecasting/imputation.

## 7. Generated EDA Charts
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/01_target_distribution.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/02_numerical_distributions.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/03_missing_values.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/04_correlation_heatmap.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/05_equipment_analysis.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/06_distance_weight_outliers.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/07_date_trends.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/08_location_analysis.png`
- `/Users/rohitmahendran/Documents/Spotter_Freight_Rate_Prediction/reports/eda/09_target_vs_features.png`
