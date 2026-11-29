# Step 4 — Vehicle-Level Train / Validation / Test Split

## Methodology (`src/split_vehicles.py`)
- **Scope:** Manufacturer 1 (`manufacturer=1`), filtering to the **100 vehicles** that have at least one snippet with a valid capacity label (out of 217 total vehicles).
- **Leakage prevention:** Split is performed strictly **by vehicle ID (`car`)** rather than by individual snippet rows, using a fixed random seed (`seed = 42`) for reproducibility. Snippets from the same vehicle are strongly correlated (overlapping sliding windows and shared battery degradation trajectory), so row-level splitting would cause severe data leakage.
- **Persistence:** Saved to `data/parquet/vehicle_splits` (`car`, `split`).

## Split Summary
| Split | Vehicles | Labelled Snippets | Share of Snippets | Mean Capacity (A·h) | StdDev (A·h) | Min – Max (A·h) |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 70 (70%) | 242,353 | 69.3% | 40.479 | 1.843 | 26.641 – 46.172 |
| `val` | 15 (15%) | 49,050 | 14.0% | 40.270 | 1.928 | 31.808 – 45.680 |
| `test` | 15 (15%) | 58,338 | 16.7% | 40.341 | 1.881 | 32.738 – 45.184 |
