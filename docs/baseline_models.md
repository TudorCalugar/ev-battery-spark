# Step 6 — Baseline and Initial Spark MLlib Models

## Validation Results (`src/train_baselines.py`)
Evaluated on the unseen **15-vehicle validation set** (`49,050` snippets) after training on the **70-vehicle training set** (`242,353` snippets):

| Model | Hyperparameters | Train Time (s) | Val RMSE (A·h) | Val MAE (A·h) | Val R² |
|---|---|---:|---:|---:|---:|
| **Mean Baseline** (`40.479 A·h`) | Constant train mean | — | 1.9394 | 1.5309 | -0.0117 |
| **Random Forest Regressor** | `numTrees=50, maxDepth=8` | 10.64 | 1.0784 | 0.7956 | 0.6872 |
| **GBT Regressor** | `maxIter=50, maxDepth=5, stepSize=0.1` | 21.01 | **1.0188** | **0.7472** | **0.7208** |

## Key Observations
- **Substantial gain over baseline:** GBT reduces validation RMSE by **47.5%** (`1.9394 -> 1.0188 A·h`) and explains **72.1%** of variance (`R² = 0.7208`) on unseen vehicles.
- **Speed vs. accuracy trade-off:** Random Forest trains roughly **2× faster** (`10.64s` vs `21.01s`) because trees are built independently in parallel, whereas GBT builds trees sequentially to correct prior residuals and achieves better accuracy.
- **Role of `mileage` (important ablation insight):** Feature importance analysis shows `mileage` accounts for `53.3%` (GBT) to `79.0%` (RF) of split importance, alongside thermal (`temp_min_mean`, `temp_max_mean`) and charging curve features (`volt_avg_delta`, `soc_delta`, `current_min`, `implied_capacity_ah`). Because the original EVBattery benchmark estimates capacity purely from charging signals without odometer metadata, Step 7 will evaluate models both **with** and **without `mileage`**.
