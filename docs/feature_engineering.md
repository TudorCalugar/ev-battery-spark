# Step 5 — Distributed Feature Engineering with Spark

## Execution Summary (`src/build_features.py`)
- **Input:** 349,741 capacity-labelled snippets from `data/parquet/snippets` joined via `F.broadcast()` with `data/parquet/vehicle_splits` (avoiding shuffle on the large array dataset).
- **Output:** `data/parquet/features` partitioned by `split` (`train`, `val`, `test`), containing **349,741 rows**, **26 numeric feature columns**, and **0 `NaN`/`null` values** (computed in **22.94s** on 12 logical cores).
- **Spark implementation:** All transformations use built-in JVM-compiled Spark SQL array functions (`aggregate`, `zip_with`, `slice`, `array_min`, `array_max`, `element_at`) rather than Python UDFs, avoiding JVM–Python serialization overhead.

## Extracted Features (26 Total)
1. **Cell Average Voltage (`volt_avg`):** `volt_avg_mean`, `volt_avg_min`, `volt_avg_max`, `volt_avg_delta` (end − start).
2. **Charging Current (`current`):** `current_mean`, `current_min`, `current_max`, `current_delta`.
3. **State of Charge (`soc`):** `soc_start`, `soc_end`, `soc_delta`.
4. **Cell Extremes (`volt_max`, `volt_min`):** `volt_max_mean`, `volt_min_mean`, `volt_spread_mean` (mean cell imbalance `volt_max - volt_min`), `volt_spread_max`.
5. **Thermal Behavior (`temp_max`, `temp_min`):** `temp_max_mean`, `temp_max_peak`, `temp_min_mean`, `temp_max_delta`, `temp_spread_mean`.
6. **Domain / Physical Charging Dynamics:**
   - `duration_s`: charging window duration (`timestamp[128] - timestamp[1]`).
   - `volt_slope`: voltage rise rate (`volt_avg_delta / duration_s`).
   - `charge_ah`: trapezoidal integral of $|I| \cdot \Delta t / 3600$ over the 127 step intervals.
   - `implied_capacity_ah` & `has_valid_implied_cap`: physical ratio `charge_ah / (soc_delta / 100)` when `soc_delta > 0.5%` (captures relative capacity scaling despite manufacturer signal anonymization).
   - `mileage`: anonymized vehicle odometer reading.
