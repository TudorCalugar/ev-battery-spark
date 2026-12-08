# EV Battery Capacity & State-of-Health (SoH) Estimation with Apache Spark

End-to-end Big Data & Machine Learning engineering pipeline built on **Apache Spark 4.0.1** (PySpark, Spark SQL, MLlib, `spark-submit`, and Structured Streaming) to estimate EV battery capacity (`A·h`) and State of Health (`SoH %`) from raw charging telemetry.

## 1. Architecture & Data Pipeline
1. **Big Data Ingestion (`src/ingest_to_parquet.py`):** Converts **629,121** raw telemetry `.pkl` files (`~7.3 GB`) into a Snappy-compressed **Apache Parquet** store (`~361 MB`, ~20× compression) preserving 128-step charging time-series arrays.
2. **EDA & Leakage-Free Vehicle Split (`src/eda_and_split.py`):** Filters **349,741** labeled snippets across **100 vehicles** and splits strictly at the **vehicle level** (`70 train / 15 val / 15 test` vehicles) so no vehicle leaks across train and evaluation sets.
3. **Distributed Feature Engineering (`src/build_features.py`):** Extracts **26 physical & statistical features** (charged `A·h` via trapezoidal integration, SOC delta, voltage slope, cell voltage/temperature spread, and odometer mileage) using native Spark SQL higher-order array functions (`aggregate`, `zip_with`, `slice`) and a `broadcast` join in ~23s without Python UDFs.
4. **MLlib Tuning & Ablation Study (`src/tune_and_evaluate.py`):** Compares **Charging-Only** (25 electrical/thermal features, odometer-independent) vs. **Full Features** (26 features) on the disjoint 15-vehicle test set.
5. **Scalability Benchmarking (`src/benchmark_scalability.py`):** Measures Strong Scaling (`1 -> 12` cores), Weak Scaling, and Shuffle Partition sensitivity (`4`, `12`, `48` partitions).
6. **Production Batch & Real-Time Streaming (`src/pipeline_spark_submit.py`, `src/live_demo_listener.py`):** Parameterized `spark-submit` CLI for fleet `SoH %` health reporting and a **Spark Structured Streaming** listener for real-time charging station telemetry.

---

## 2. Held-Out Test Results (15 Unseen Vehicles, 58,338 Snippets)

| Model | Feature Set | Snippet RMSE (A·h) | Snippet MAE (A·h) | Snippet R² | Vehicle-Level RMSE (A·h) |
|---|---|---:|---:|---:|---:|
| Mean Baseline | — | 1.8859 | 1.5349 | -0.0054 | — |
| **GBT Regressor** (`maxIter=80, maxDepth=6`) | **Charging-Only (25, no mileage)** | **1.5636** | **1.2599** | **0.3089** | **0.9182** |
| **GBT Regressor** (`maxIter=80, maxDepth=5`) | **Full Features (26, with mileage)** | **0.9525** | **0.7227** | **0.7435** | **0.6803** |

- **Practical takeaway:** Even without odometer data (`mileage`), aggregating snippet predictions per vehicle reaches **`0.9182 A·h` RMSE** (~2.1% SoH error relative to a `43.0 A·h` nominal pack), making diagnostics resilient to battery replacements or odometer resets.

---

## 3. Spark Scalability Benchmarks

| Cores | Feature Eng. (s) | ML Training (s) | Total Time (s) | Speedup | Parallel Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 39.33 | 39.49 | 78.82 | 1.00× | 100.0% |
| 2 | 18.17 | 23.68 | 41.85 | 1.88× | 94.0% |
| 4 | 16.24 | 17.38 | 33.62 | 2.34× | 58.5% |
| 12 | 15.65 | 16.34 | 31.98 | 2.46× | 20.5% |

- **Partition sensitivity (12 cores):** `4` partitions (`20.75s`) and `12` partitions (`22.12s`) outperform over-partitioned `48` partitions (`38.52s`) due to reduced task scheduling and histogram aggregation overhead.

---

## 4. Quickstart & Live Demo

### A. Batch Fleet Health Report (`spark-submit`)

    spark-submit \
      --master "local[*]" \
      --driver-memory 6g \
      --conf spark.sql.shuffle.partitions=12 \
      src/pipeline_spark_submit.py \
      --mode score \
      --model-path results/best_charging_only_model \
      --output-path results/fleet_health_report

### B. Real-Time Streaming Demo (`Spark Structured Streaming`)
1. Start the live stream listener in Terminal 1:

       python src/live_demo_listener.py

2. Edit vehicle charging parameters in `demo_masina_noua.py` and send telemetry from Terminal 2:

       python demo_masina_noua.py

## Detailed Documentation
- `docs/eda_and_split.md` — Dataset distributions & vehicle-level splitting rationale
- `docs/feature_engineering.md` — Physics formulas & Spark SQL array optimizations
- `docs/tuning_and_evaluation.md` — Validation grid, test metrics & error analysis by capacity regime
- `docs/scalability_analysis.md` — Strong/Weak scaling & partition benchmarks
- `docs/production_pipeline.md` — `spark-submit` CLI architecture
