# Step 7 — Hyperparameter Tuning, Ablation Study & Test Evaluation

## 1. Leakage-Free Validation Tuning (`src/tune_and_evaluate.py`)
Rather than Spark's row-level `CrossValidator` (which would leak snippets from the same vehicle across folds), hyperparameters were tuned strictly on the disjoint **15-vehicle validation set** (`49,050` snippets) and evaluated once on the held-out **15-vehicle test set** (`58,338` snippets).

### Validation Grid Results
| Feature Set | Model | Hyperparameters | Train Time (s) | Val RMSE (A·h) | Val MAE (A·h) | Val R² |
|---|---|---|---:|---:|---:|---:|
| Charging-Only (25) | Random Forest | `numTrees=50, maxDepth=8` | 13.87 | 1.7177 | 1.3747 | 0.2064 |
| Charging-Only (25) | GBT | `maxIter=50, maxDepth=5, stepSize=0.1` | 20.77 | 1.6438 | 1.3065 | 0.2732 |
| **Charging-Only (25)** | **GBT** | `maxIter=80, maxDepth=6, stepSize=0.08` | 36.60 | **1.6160** | **1.2732** | **0.2976** |
| Full Features (26) | Random Forest | `numTrees=50, maxDepth=8` | 8.46 | 1.0784 | 0.7956 | 0.6872 |
| Full Features (26) | GBT | `maxIter=50, maxDepth=5, stepSize=0.1` | 16.96 | 1.0188 | 0.7472 | 0.7208 |
| **Full Features (26)** | **GBT** | `maxIter=80, maxDepth=5, stepSize=0.08` | 28.20 | **1.0173** | **0.7455** | **0.7217** |
| Full Features (26) | GBT | `maxIter=80, maxDepth=6, stepSize=0.08` | 35.06 | 1.0296 | 0.7581 | 0.7149 |

## 2. Final Held-Out Test Evaluation (15 Unseen Vehicles)
| Model | Snippet RMSE (A·h) | Snippet MAE (A·h) | Snippet R² | Vehicle-Level Aggregated RMSE (A·h) |
|---|---:|---:|---:|---:|
| **Mean Baseline** (`40.479 A·h`) | 1.8859 | 1.5349 | -0.0054 | — |
| **Best Charging-Only GBT** (no `mileage`) | **1.5636** | **1.2599** | **0.3089** | **0.9182** |
| **Best Full Features GBT** (with `mileage`) | **0.9525** | **0.7227** | **0.7435** | **0.6803** |

## 3. Error Analysis by Capacity Regime (Test Set)
- **Normal capacity (`38–42 A·h`, 39,892 snippets):** Lowest error (`RMSE = 1.1553 A·h` Charging-Only; `0.8329 A·h` Full) and near-zero bias (`+0.23` / `+0.08 A·h`).
- **Tail regimes (`<38 A·h` degraded & `>42 A·h` high capacity):** Both models exhibit regression-toward-the-mean bias (over-predicting degraded packs by `+1.90` / `+0.89 A·h` and under-predicting high-capacity packs by `-1.99` / `-0.69 A·h`) due to fewer training vehicles at the distribution tails.
- **Practical takeaway:** Aggregating snippet predictions per vehicle reduces RMSE by **41%** for the Charging-Only model (`1.5636 -> 0.9182 A·h`), confirming that pure electrical/thermal charging dynamics provide reliable battery health diagnostics without odometer dependence.
