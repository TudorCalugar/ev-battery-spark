# Step 8 — Spark Scalability & Performance Analysis

## Experimental Setup (`src/benchmark_scalability.py`)
We benchmarked the end-to-end distributed workload — Parquet ingestion, `broadcast` join, 25-feature array extraction, and GBT Regressor training (`maxIter=25, maxDepth=5`) — on Ubuntu WSL2 (12 logical threads, `6 GB` driver heap).

## 1. Strong Scaling (Fixed 100% Dataset, 1 to 12 Cores)
| Cores | Feature Eng. (s) | ML Training (s) | Total Time (s) | Speedup | Parallel Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 39.33 | 39.49 | 78.82 | 1.00× | 100.0% |
| 2 | 18.17 | 23.68 | 41.85 | 1.88× | 94.0% |
| 4 | 16.24 | 17.38 | 33.62 | 2.34× | 58.5% |
| 8 | 15.99 | 18.39 | 34.38 | 2.29× | 28.6% |
| 12 | 15.65 | 16.34 | 31.98 | 2.46× | 20.5% |

- **Interpretation:** Near-linear scaling up to 2 cores (`1.88×`, `94.0%` efficiency), followed by Amdahl's Law saturation beyond 4 physical cores due to shared memory bandwidth, WSL2 virtualized disk I/O, and per-level driver histogram synchronization in sequential GBT training.

## 2. Weak Scaling (Proportional Data per Core)
| Cores | Data Fraction | Train Rows | Feature Eng. (s) | ML Training (s) | Total Time (s) | Weak Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 25% | 60,638 | 9.36 | 9.65 | 19.01 | 100.0% |
| 6 | 50% | 121,337 | 9.02 | 9.40 | 18.42 | 103.2% |
| 12 | 100% | 242,353 | 13.07 | 12.38 | 25.44 | 74.7% |

- **Interpretation:** Doubling both data and cores from 3 to 6 maintains flat execution time (`103.2%` weak efficiency); scaling to all 12 logical threads (hyper-threading on 6 physical cores) introduces modest memory-bus contention (`74.7%` efficiency).

## 3. Partition Sensitivity (12 Cores, 100% Dataset)
| Shuffle Partitions | Feature Eng. (s) | ML Training (s) | Total Time (s) |
|---:|---:|---:|---:|
| 4 | 10.36 | 10.39 | 20.75 |
| 12 | 10.24 | 11.88 | 22.12 |
| 48 | 11.85 | 26.67 | 38.52 |

- **Interpretation:** `4–12` partitions keep ~20k–60k rows per partition and achieve optimal throughput, whereas over-partitioning (`48` partitions) increases task scheduling and tree-histogram aggregation overhead by **~74%** (`22.12s -> 38.52s`).
