# Raw EVBattery Dataset Structure (Verified)

## Disk Layout & Size
- **Dataset 1 (`data/raw/battery_dataset1/battery_dataset1/`):** ~7.3 GB on disk.
  - `data/`: **629,121** individual `.pkl` files (`0.pkl` .. `629120.pkl`), ~11 KB each (one file per charging snippet).
  - `label/label.csv`: 2.0 KB CSV file mapping `car` ID (0..216) to binary vehicle-level anomaly label (`0` or `1`).
- **Code package (`data/raw/battery_dataset_neurips23dataset_code/`):** reference PyTorch code from the authors (`capacity_estimation/capacity_dataset.py`).

## Internal Structure of a `.pkl` File
Each file is serialized with `torch.save()` and loads via `torch.load(path, weights_only=False)` as a Python `tuple` of length 2: `(time_series, metadata)`.

### 1. `time_series` (`obj[0]`)
- **Type & Shape:** `numpy.ndarray` of shape `(128, 8)` and dtype `float64`.
- **Columns (verified from sample rows):**
  0. `volt_avg` — Average cell voltage (V), e.g. `3.665` to `3.676` V.
  1. `current` — Charging current (A), negative sign convention, e.g. `-9.8` A.
  2. `soc` — State of Charge (%), e.g. `42.5` to `44.8`.
  3. `volt_max` — Maximum cell voltage (V).
  4. `volt_min` — Minimum cell voltage (V).
  5. `temp_max` — Maximum cell temperature (°C).
  6. `temp_min` — Minimum cell temperature (°C).
  7. `timestamp` — Relative step timestamp in seconds (e.g. `0, 10, ..., 1270`), shifted/scaled during anonymization.

### 2. `metadata` (`obj[1]`)
- **Type:** `collections.OrderedDict` with 5 keys:
  - `label` (`str`): Health/anomaly label string (e.g. `'00'`).
  - `car` (`int`): Vehicle identifier (`0` to `216` in Dataset 1).
  - `charge_segment` (`str`): Index of the charging snippet/segment.
  - `mileage` (`float`): Anonymized odometer value (shifted and scaled; do not interpret physically).
  - `capacity` (`int` or `np.float64`): Target battery capacity in A·h (e.g. `35.87`). Equals `0` when the snippet is unlabelled.

## Big Data Implications
- **Small Files Problem & Non-Splittable Format:** 629,121 tiny PyTorch pickle files cannot be read natively or in parallel by Apache Spark and incur heavy filesystem metadata overhead.
- **Next Step:** Convert the raw `.pkl` files into partitioned Apache Parquet files so Spark can read them in parallel with columnar pruning and compression.
