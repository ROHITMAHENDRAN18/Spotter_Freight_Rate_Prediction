# Loom Presentation Script (2–3 Minutes, Camera ON)

**Estimated Duration:** ~2 minutes 40 seconds (~390 words at a natural speaking pace)  
**Setup:** Camera ON, screen sharing VS Code / terminal with `reports/eda/07_date_trends.png`, `src/train.py`, `reports/metrics/model_comparison.md`, and `scorer_results/candidate_december.png` open in tabs.

---

### 1. Introduction & Problem Statement (0:00 – 0:25)
"Hi Spotter team! I'm Rohit, and today I'll walk through my solution for the Spotter Machine Learning Engineer Freight Rate Prediction assessment.

The goal is to predict `posted_rate` for spot truckload shipments using 48,000 labeled loads from January through October 2025, generate predictions for 12,000 future loads in November and December, and produce a 31-day December forecast for a fixed route from Lexington to Fort Wayne."

---

### 2. Key EDA Findings & Data-Quality Issues (0:25 – 1:15)
"During exploratory analysis, I uncovered three critical things that shaped my entire design:

First, there is a strict **temporal split**—training ends October 31, while validation covers November and December—plus **8 completely unseen cities** and 736 unseen routes in validation.

Second, I found **data-quality issues**: missing `weight` and `market_index` values, and **292 negative weight rows** in training (and 145 in validation) down to `-47,500` pounds. Testing on held-out months proved these were sign-flip bugs: taking `abs(weight)` cut error on those rows by 16.4%, so I recover `abs(weight)` and preserve missingness and negative flags.

Third, and most importantly, **`quote_signal` suffers severe regime drift**. It correlates positively with rate per mile in months 1, 2, 3, 6, and 9, flips to negative correlation in months 4, 5, 7, and 10, and collapses into pure uncorrelated noise in month 8—and in validation months 11 and 12, its variance and correlations match that exact noisy regime. Similarly, `market_index` shifts downward in the fall, and neither column exists in the December chart inputs. Dropping both prevents drift and unifies the inference schema."

---

### 3. Feature Engineering & Validation Strategy (1:15 – 1:55)
"Instead of random K-Fold splitting, which would leak future regimes, I used **4-fold expanding chronological cross-validation** across months 7 through 10, plus an **8-city unseen holdout split** to verify spatial generalization.

For features, rather than one-hot encoding city names that fail on unseen cities, I used pickup and delivery coordinates to engineer haversine distance, road circuity, bearing, load weight per mile, and cyclical day-of-week features. I also reformulated the target to **predict rate-per-mile** and multiply by distance at inference, which immediately dropped linear Ridge MAE from \$137.38 to \$111.45."

---

### 4. Model Selection, Code Walkthrough & Results (1:55 – 2:40)
"Comparing seven model families with an L1 objective to stay robust against ~1.4% extreme target outliers, **tuned XGBoost (`reg:absoluteerror`)** performed best—achieving **\$101.43 mean MAE** (**\$32.15 median AE**, **0.8273 R²**) across chronological folds, **\$98.02 MAE** on the Sep–Oct holdout, and **\$113.98 MAE** (**0.8712 R²**) on 8 completely unseen cities.

In code, `src/preprocessing.py` and `src/feature_engineering.py` wrap all logic in leakage-free scikit-learn transformers inside `FreightRateModel`, saved to `models/trained/final_model.joblib`. Both `validation_predictions.csv` (12,000 loads) and `data/december_chart_inputs.csv` (31 December dates) pass the official `score.py` validator, producing `candidate_december.png` showing the learned mid-week capacity tightening and weekend softening cycle, and all 10 pytest checks pass. Thank you!"
