# Step 2 — Ingestion to Partitioned Parquet

## Conversion Summary
- **Input:** 629,121 individual `.pkl` files (`data/raw/battery_dataset1/battery_dataset1/data/`), **7.3 GB** total.
- **Script:** `src/ingest_to_parquet.py` (processes files in batches of 50,000 snippets using `torch.load` and `pyarrow.parquet` with Snappy compression).
- **Output:** 13 compact Parquet files (`part-000.parquet` .. `part-012.parquet`) under `data/parquet/snippets/manufacturer=1/`, occupying **361 MB** (~20x disk footprint reduction).

## Schema Design Choice
- **One row per snippet** with scalar metadata columns (`snippet_id`, `car`, `charge_segment`, `mileage`, `capacity`, `has_capacity`, `raw_label`, `vehicle_anomaly_label`) and 8 signal columns stored as `array<double>` of length 128 (`volt_avg`, `current`, `soc`, `volt_max`, `volt_min`, `temp_max`, `temp_min`, `timestamp`).
- Keeping all 128 time steps in array columns on a single row avoids an expensive `groupBy` / shuffle across ~80.5 million exploded rows during per-snippet feature engineering.
- Hive-style partitioning (`manufacturer=1`) enables partition pruning and straightforward extension to datasets 2 and 3.

## PySpark Verification Results
| Metric | Verified Value | Paper Reference (Dataset 1) |
|---|---|---|
| Total snippets | 629,121 | 629,121 |
| Unique vehicles | 217 | 217 |
| Snippets with capacity label | 349,741 | 349,741 |
| Capacity range (A·h) | 26.64 – 46.17 | ~28.28 – 46.23 (overall) |
