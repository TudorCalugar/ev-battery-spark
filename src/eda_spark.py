import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main():
    t0 = time.time()
    spark = (
        SparkSession.builder
        .appName("EVBattery_EDA")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.parquet.columnarReaderBatchSize", "512")
        .config("spark.sql.shuffle.partitions", "12")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet("data/parquet/snippets")

    print("=== 1. OVERALL COUNTS ===")
    total = df.count()
    labelled_df = df.filter(F.col("has_capacity"))
    labelled = labelled_df.count()
    print(f"Total snippets: {total} | Labelled: {labelled} ({labelled / total * 100:.2f}%) | Unlabelled: {total - labelled}")

    print("\n=== 2. CAPACITY DISTRIBUTION (LABELLED SNIPPETS) ===")
    labelled_df.select(
        F.count("capacity").alias("count"),
        F.round(F.mean("capacity"), 3).alias("mean"),
        F.round(F.stddev("capacity"), 3).alias("stddev"),
        F.round(F.min("capacity"), 3).alias("min"),
        F.round(F.expr("percentile_approx(capacity, 0.25)"), 3).alias("p25"),
        F.round(F.expr("percentile_approx(capacity, 0.50)"), 3).alias("median"),
        F.round(F.expr("percentile_approx(capacity, 0.75)"), 3).alias("p75"),
        F.round(F.max("capacity"), 3).alias("max"),
    ).show()

    print("=== 3. CAPACITY HISTOGRAM (2 A*h BINS) ===")
    labelled_df.withColumn("cap_bin", (F.floor(F.col("capacity") / 2) * 2).cast("int")) \
        .groupBy("cap_bin") \
        .agg(F.count("*").alias("snippet_count")) \
        .orderBy("cap_bin") \
        .show(20)

    print("=== 4. VEHICLE-LEVEL SUMMARY ===")
    veh_stats = df.groupBy("car").agg(
        F.count("*").alias("total_snippets"),
        F.sum(F.col("has_capacity").cast("int")).alias("labelled_snippets"),
        F.min("capacity").alias("min_cap"),
        F.max("capacity").alias("max_cap"),
        F.max("vehicle_anomaly_label").alias("is_anomalous"),
    ).withColumn("cap_drop", F.col("max_cap") - F.col("min_cap"))

    veh_stats.select(
        F.count("*").alias("total_cars"),
        F.sum((F.col("labelled_snippets") > 0).cast("int")).alias("cars_with_labels"),
        F.sum("is_anomalous").alias("anomalous_cars"),
        F.round(F.mean("total_snippets"), 1).alias("avg_snippets_per_car"),
        F.min("labelled_snippets").alias("min_labelled_per_car"),
        F.round(F.expr("percentile_approx(labelled_snippets, 0.5)"), 1).alias("median_labelled_per_car"),
        F.max("labelled_snippets").alias("max_labelled_per_car"),
        F.round(F.mean("cap_drop"), 3).alias("avg_cap_range_per_car"),
        F.round(F.max("cap_drop"), 3).alias("max_cap_range_per_car"),
    ).show()

    print("=== 5. SIGNAL QUALITY CHECKS (ARRAY LENGTH & NaN/NULL) ===")
    signal_cols = ["volt_avg", "current", "soc", "volt_max", "volt_min", "temp_max", "temp_min", "timestamp"]
    quality_exprs = [
        F.sum((F.size("volt_avg") != 128).cast("int")).alias("bad_length_rows")
    ]
    for c in signal_cols:
        quality_exprs.append(
            F.sum(F.exists(F.col(c), lambda x: x.isNull() | F.isnan(x)).cast("int")).alias(f"{c}_has_nan")
        )
    df.select(*quality_exprs).show()

    print(f"EDA finished in {time.time() - t0:.2f}s.")
    spark.stop()


if __name__ == "__main__":
    main()
