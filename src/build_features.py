import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def array_mean(col_name: str):
    c = F.col(col_name)
    return F.aggregate(c, F.lit(0.0), lambda acc, x: acc + x) / F.size(c)


def array_delta(col_name: str):
    c = F.col(col_name)
    return F.element_at(c, -1) - F.element_at(c, 1)


def main():
    t0 = time.time()
    spark = (
        SparkSession.builder
        .appName("EVBattery_FeatureEngineering")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.parquet.columnarReaderBatchSize", "512")
        .config("spark.sql.shuffle.partitions", "12")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    snippets = spark.read.parquet("data/parquet/snippets").filter(F.col("has_capacity"))
    splits = spark.read.parquet("data/parquet/vehicle_splits")

    # Broadcast join avoids shuffling the large snippets dataset
    df = snippets.join(F.broadcast(splits), on="car", how="inner")

    # Helper arrays for cell voltage spread and temperature spread across the 128 steps
    volt_spread_arr = F.zip_with(F.col("volt_max"), F.col("volt_min"), lambda vmax, vmin: vmax - vmin)
    temp_spread_arr = F.zip_with(F.col("temp_max"), F.col("temp_min"), lambda tmax, tmin: tmax - tmin)

    # Step-by-step time deltas (127 intervals) and trapezoidal |current| * dt / 3600 (in A*h)
    ts_prev = F.slice(F.col("timestamp"), 1, 127)
    ts_next = F.slice(F.col("timestamp"), 2, 127)
    dt_arr = F.zip_with(ts_next, ts_prev, lambda t2, t1: F.greatest(t2 - t1, F.lit(0.0)))

    cur_prev = F.slice(F.col("current"), 1, 127)
    cur_next = F.slice(F.col("current"), 2, 127)
    cur_step_mean = F.zip_with(cur_prev, cur_next, lambda i1, i2: (F.abs(i1) + F.abs(i2)) / F.lit(2.0))
    step_ah_arr = F.zip_with(cur_step_mean, dt_arr, lambda i_avg, dt: i_avg * dt / F.lit(3600.0))

    features_df = (
        df
        # Basic signal statistics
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
        # Derived physical / domain features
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
    )

    feature_cols = [
        "volt_avg_mean", "volt_avg_min", "volt_avg_max", "volt_avg_delta",
        "current_mean", "current_min", "current_max", "current_delta",
        "soc_start", "soc_end", "soc_delta",
        "volt_max_mean", "volt_min_mean",
        "temp_max_mean", "temp_max_peak", "temp_min_mean", "temp_max_delta",
        "duration_s", "volt_slope",
        "volt_spread_mean", "volt_spread_max", "temp_spread_mean",
        "charge_ah", "implied_capacity_ah", "has_valid_implied_cap",
        "mileage",
    ]

    out_df = features_df.select("snippet_id", "car", "split", "capacity", *feature_cols)

    out_path = "data/parquet/features"
    out_df.write.mode("overwrite").partitionBy("split").parquet(out_path)

    # Verify written features
    written = spark.read.parquet(out_path)
    total_rows = written.count()
    null_checks = written.select([
        F.sum((F.col(c).isNull() | F.isnan(F.col(c))).cast("int")).alias(c)
        for c in feature_cols
    ]).collect()[0].asDict()
    bad_cols = {k: v for k, v in null_checks.items() if v > 0}

    print(f"Features written to {out_path} in {time.time() - t0:.2f}s.")
    print(f"Total rows: {total_rows} | Feature columns: {len(feature_cols)} | Columns with NaN/Null: {bad_cols}")
    written.select("split", "car", "capacity", "charge_ah", "soc_delta", "implied_capacity_ah", "volt_slope").show(5)
    spark.stop()


if __name__ == "__main__":
    main()
