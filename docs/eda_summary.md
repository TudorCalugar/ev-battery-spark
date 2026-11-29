# Step 3 — Exploratory Data Analysis (Dataset 1)

## Key Findings (Executed with `src/eda_spark.py` in 19.2s)
- **Label coverage:** Out of **629,121** total snippets, **349,741 (55.59%)** have a valid capacity label; 279,380 are unlabelled and excluded from supervised training/evaluation.
- **Target (`capacity`) distribution:** Mean = **40.427 A·h**, StdDev = **1.863 A·h**, Median = **40.474 A·h**, IQR = `[39.192, 41.614]`, Min = **26.641 A·h**, Max = **46.172 A·h**. Most samples lie in the 38–42 A·h range, with a left tail of degraded batteries (26–36 A·h).
  - *Modelling implication:* A trivial mean-prediction baseline yields an RMSE of ~1.86 A·h; useful ML models must improve substantially over this threshold.
- **Vehicle-level distribution:** Only **100 out of 217 vehicles** have labelled snippets (up to 9,101 labelled snippets on a single vehicle). Within a single vehicle, capacity varies by **6.76 A·h on average** (up to 15.75 A·h) as the battery ages, reinforcing the necessity of a **vehicle-level split** to prevent data leakage.
- **Signal integrity:** All 629,121 snippets have exact length `128` across all 8 time-series channels with **0 `NaN` or `null` values**.
