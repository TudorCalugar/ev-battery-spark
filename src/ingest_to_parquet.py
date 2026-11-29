import os
import time
import glob
import torch
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = "data/raw/battery_dataset1/battery_dataset1"
OUT_DIR = "data/parquet/snippets/manufacturer=1"
BATCH_SIZE = 50000

SIGNAL_COLS = [
    "volt_avg",
    "current",
    "soc",
    "volt_max",
    "volt_min",
    "temp_max",
    "temp_min",
    "timestamp",
]

SCHEMA = pa.schema([
    ("snippet_id", pa.int64()),
    ("car", pa.int32()),
    ("charge_segment", pa.string()),
    ("mileage", pa.float64()),
    ("capacity", pa.float64()),
    ("has_capacity", pa.bool_()),
    ("raw_label", pa.string()),
    ("vehicle_anomaly_label", pa.int32()),
    ("volt_avg", pa.list_(pa.float64())),
    ("current", pa.list_(pa.float64())),
    ("soc", pa.list_(pa.float64())),
    ("volt_max", pa.list_(pa.float64())),
    ("volt_min", pa.list_(pa.float64())),
    ("temp_max", pa.list_(pa.float64())),
    ("temp_min", pa.list_(pa.float64())),
    ("timestamp", pa.list_(pa.float64())),
])


def main():
    start_time = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load vehicle-level anomaly labels from label.csv
    label_df = pd.read_csv(os.path.join(RAW_DIR, "label", "label.csv"))
    car_anomaly_map = dict(zip(label_df["car"].astype(int), label_df["label"].astype(int)))

    pkl_files = glob.glob(os.path.join(RAW_DIR, "data", "*.pkl"))
    # Sort numerically by snippet_id (e.g., 0.pkl, 1.pkl, ..., 629120.pkl)
    pkl_files.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))

    total_files = len(pkl_files)
    print(f"Found {total_files} raw pickle files. Starting conversion in batches of {BATCH_SIZE}...")

    batch_rows = []
    part_idx = 0

    for i, path in enumerate(pkl_files):
        snippet_id = int(os.path.splitext(os.path.basename(path))[0])
        ts, meta = torch.load(path, weights_only=False)

        cap_val = float(meta["capacity"])
        car_id = int(meta["car"])

        row = {
            "snippet_id": snippet_id,
            "car": car_id,
            "charge_segment": str(meta["charge_segment"]),
            "mileage": float(meta["mileage"]),
            "capacity": cap_val if cap_val != 0.0 else None,
            "has_capacity": cap_val != 0.0,
            "raw_label": str(meta["label"]),
            "vehicle_anomaly_label": car_anomaly_map.get(car_id, 0),
        }

        for col_idx, col_name in enumerate(SIGNAL_COLS):
            row[col_name] = ts[:, col_idx].tolist()

        batch_rows.append(row)

        if len(batch_rows) == BATCH_SIZE or (i + 1) == total_files:
            table = pa.Table.from_pylist(batch_rows, schema=SCHEMA)
            out_path = os.path.join(OUT_DIR, f"part-{part_idx:03d}.parquet")
            pq.write_table(table, out_path, compression="snappy")
            elapsed = time.time() - start_time
            print(f"  Wrote {out_path} ({len(batch_rows)} rows) — total {i + 1}/{total_files} [{elapsed:.1f}s]")
            batch_rows.clear()
            part_idx += 1

    print(f"Conversion completed in {time.time() - start_time:.1f}s.")


if __name__ == "__main__":
    main()
