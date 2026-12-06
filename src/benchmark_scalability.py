import json
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor


FEATURE_COLS = [
    "volt_avg_mean", "volt_avg_min", "volt_avg_max", "volt_avg_delta",
    "current_mean", "current_min", "current_max", "current_delta",
    "soc_start", "soc_end", "soc_delta",
    "volt_max_mean", "volt_min_mean",
    "temp_max_mean", "temp_max_peak", "temp_min_mean", "temp_max_delta",
    "duration_s", "volt_slope",
    "volt_spread_mean", "volt_spread_max", "temp_spread_mean",
    "charge_ah", "implied_capacity_ah", "has_valid_implied_cap",
]


def array_mean(col_name: str):
    c = F.col(col_name)
    return F.aggregate(c, F.lit(0.0), lambda acc, x: acc + x) / F.size(c)


def array_delta(col_name: str):
    c = F.col(col_name)
    return F.element_at(c, -1) - F.element_at(c, 1)


def run_workload(cores: int, data_fraction: float, shuffle_partitions: int) -> dict:
    spark = (
        SparkSession.builder
        .appName(f"EVBattery_Bench_c{cores}_f{int(data_fraction*100)}_p{shuffle_partitions}")
        .master(f"local[{cores}]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.parquet.columnarReaderBatchSize", "512")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    t_total = time.time()

    # Stage 1: Read Parquet + Broadcast Join + Distributed Feature Engineering
    t_fe = time.time()
    snippets = spark.read.parquet("data/parquet/snippets").filter(F.col("has_capacity"))
    if data_fraction < 1.0:
        snippets = snippets.sample(withReplacement=False, fraction=data_fraction, seed=42)
    splits = spark.read.parquet("data/parquet/vehicle_splits")
    df = snippets.join(F.broadcast(splits), on="car", how="inner")

    volt_spread_arr = F.zip_with(F.col("volt_max"), F.col("volt_min"), lambda vmax, vmin: vmax - vmin)
    temp_spread_arr = F.zip_with(F.col("temp_max"), F.col("temp_min"), lambda tmax, tmin: tmax - tmin)
    ts_prev = F.slice(F.col("timestamp"), 1, 127)
    ts_next = F.slice(F.col("timestamp"), 2, 127)
    dt_arr = F.zip_with(ts_next, ts_prev, lambda t2, t1: F.greatest(t2 - t1, F.lit(0.0)))
    cur_prev = F.slice(F.col("current"), 1, 127)
    cur_next = F.slice(F.col("current"), 2, 127)
    cur_step_mean = F.zip_with(cur_prev, cur_next, lambda i1, i2: (F.abs(i1) + F.abs(i2)) / F.lit(2.0))
    step_ah_arr = F.zip_with(cur_step_mean, dt_arr, lambda i_avg, dt: i_avg * dt / F.lit(3600.0))

    feat_df = (
        df
        .withColumn("volt_avg_mean", array_mean("volt_avg"))
        .withColumn("volt_avg_min", F.array_min("volt_avg"))
        .withColumn("volt_avg_max", F.array_max("volt_avg"))
        .withColumn("volt_avg_delta", array_delta("volt_avg"))
        .withColumn("current_mean", array_mean("current"))
        .withColumn("current_min", F.array_min("current"))
        .withColumn("current_max", F.array_max("current"))
        .withColumn("current_delta", array_delta("current"))
        .withColumn("soc_start", F.element_at("soc", 1))
        .withColumn("soc_end", F.element_at("soc", -1))
        .withColumn("soc_delta", array_delta("soc"))
        .withColumn("volt_max_mean", array_mean("volt_max"))
        .withColumn("volt_min_mean", array_mean("volt_min"))
        .withColumn("temp_max_mean", array_mean("temp_max"))
        .withColumn("temp_max_peak", F.array_max("temp_max"))
        .withColumn("temp_min_mean", array_mean("temp_min"))
        .withColumn("temp_max_delta", array_delta("temp_max"))
        .withColumn("duration_s", F.greatest(array_delta("timestamp"), F.lit(1.0)))
        .withColumn("volt_slope", F.col("volt_avg_delta") / F.col("duration_s"))
        .withColumn("volt_spread_mean", F.aggregate(volt_spread_arr, F.lit(0.0), lambda a, x: a + x) / F.lit(128.0))
        .withColumn("volt_spread_max", F.array_max(volt_spread_arr))
        .withColumn("temp_spread_mean", F.aggregate(temp_spread_arr, F.lit(0.0), lambda a, x: a + x) / F.lit(128.0))
        .withColumn("charge_ah", F.aggregate(step_ah_arr, F.lit(0.0), lambda a, x: a + x))
        .withColumn(
            "implied_capacity_ah",
            F.when(F.col("soc_delta") > 0.5, F.col("charge_ah") / (F.col("soc_delta") / F.lit(100.0)))
             .otherwise(F.lit(0.0))
        )
        .withColumn("has_valid_implied_cap", (F.col("soc_delta") > 0.5).cast("double"))
        .select("split", "capacity", *FEATURE_COLS)
    )

    train_df = feat_df.filter(F.col("split") == "train").repartition(shuffle_partitions).cache()
    n_train = train_df.count()
    fe_time = round(time.time() - t_fe, 2)

    # Stage 2: Distributed MLlib Training (GBT)
    t_ml = time.time()
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="capacity",
        maxIter=25,
        maxDepth=5,
        stepSize=0.1,
        maxMemoryInMB=64,
        seed=42,
    )
    _ = Pipeline(stages=[assembler, gbt]).fit(train_df)
    ml_time = round(time.time() - t_ml, 2)
    total_time = round(time.time() - t_total, 2)

    train_df.unpersist()
    spark.stop()
    time.sleep(1)

    return {
        "cores": cores,
        "data_fraction": data_fraction,
        "shuffle_partitions": shuffle_partitions,
        "train_rows": n_train,
        "fe_time_s": fe_time,
        "ml_time_s": ml_time,
        "total_time_s": total_time,
    }


def main():
    report = {"strong_scaling": [], "weak_scaling": [], "partition_tuning": []}

    print("=== 1. STRONG SCALING (100% dataset, varying cores: 1, 2, 4, 8, 12) ===")
    t1 = None
    for cores in [1, 2, 4, 8, 12]:
        res = run_workload(cores=cores, data_fraction=1.0, shuffle_partitions=12)
        if cores == 1:
            t1 = res["total_time_s"]
        res["speedup"] = round(t1 / res["total_time_s"], 2)
        res["efficiency_pct"] = round((res["speedup"] / cores) * 100.0, 1)
        report["strong_scaling"].append(res)
        print(
            f"  Cores={cores:2d} | FE={res['fe_time_s']:5.2f}s | ML={res['ml_time_s']:5.2f}s | "
            f"Total={res['total_time_s']:5.2f}s | Speedup={res['speedup']:4.2f}x | Eff={res['efficiency_pct']:5.1f}%"
        )

    print("\n=== 2. WEAK SCALING (proportional data per core: 25%@3c, 50%@6c, 100%@12c) ===")
    base_weak = None
    for cores, frac in [(3, 0.25), (6, 0.50), (12, 1.00)]:
        res = run_workload(cores=cores, data_fraction=frac, shuffle_partitions=cores)
        if base_weak is None:
            base_weak = res["total_time_s"]
        res["scaled_efficiency_pct"] = round((base_weak / res["total_time_s"]) * 100.0, 1)
        report["weak_scaling"].append(res)
        print(
            f"  Cores={cores:2d} ({int(frac*100):3d}% data, n={res['train_rows']:6d}) | "
            f"FE={res['fe_time_s']:5.2f}s | ML={res['ml_time_s']:5.2f}s | "
            f"Total={res['total_time_s']:5.2f}s | WeakEff={res['scaled_efficiency_pct']:5.1f}%"
        )

    print("\n=== 3. PARTITION SENSITIVITY (12 cores, 100% data, partitions: 4, 12, 48) ===")
    for parts in [4, 12, 48]:
        res = run_workload(cores=12, data_fraction=1.0, shuffle_partitions=parts)
        report["partition_tuning"].append(res)
        print(
            f"  Partitions={parts:2d} | FE={res['fe_time_s']:5.2f}s | "
            f"ML={res['ml_time_s']:5.2f}s | Total={res['total_time_s']:5.2f}s"
        )

    with open("results/scalability_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved scalability benchmark results to results/scalability_metrics.json")


if __name__ == "__main__":
    main()
