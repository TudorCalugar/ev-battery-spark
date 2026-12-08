import argparse
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator


NOMINAL_CAPACITY_AH = 43.0

CHARGING_FEATURES = [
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


def extract_features(df):
    volt_spread_arr = F.zip_with(F.col("volt_max"), F.col("volt_min"), lambda vmax, vmin: vmax - vmin)
    temp_spread_arr = F.zip_with(F.col("temp_max"), F.col("temp_min"), lambda tmax, tmin: tmax - tmin)
    ts_prev = F.slice(F.col("timestamp"), 1, 127)
    ts_next = F.slice(F.col("timestamp"), 2, 127)
    dt_arr = F.zip_with(ts_next, ts_prev, lambda t2, t1: F.greatest(t2 - t1, F.lit(0.0)))
    cur_prev = F.slice(F.col("current"), 1, 127)
    cur_next = F.slice(F.col("current"), 2, 127)
    cur_step_mean = F.zip_with(cur_prev, cur_next, lambda i1, i2: (F.abs(i1) + F.abs(i2)) / F.lit(2.0))
    step_ah_arr = F.zip_with(cur_step_mean, dt_arr, lambda i_avg, dt: i_avg * dt / F.lit(3600.0))

    return (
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
    )


def parse_args():
    p = argparse.ArgumentParser(description="EV Battery Capacity Spark-Submit Pipeline")
    p.add_argument("--mode", choices=["train", "score"], required=True)
    p.add_argument("--snippets-path", default="data/parquet/snippets")
    p.add_argument("--splits-path", default="data/parquet/vehicle_splits")
    p.add_argument("--model-path", default="results/best_charging_only_model")
    p.add_argument("--output-path", default="results/fleet_health_report")
    p.add_argument("--include-mileage", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    spark = (
        SparkSession.builder
        .appName(f"EVBattery_SparkSubmit_{args.mode}")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    feature_cols = CHARGING_FEATURES + (["mileage"] if args.include_mileage else [])

    snippets = spark.read.parquet(args.snippets_path).filter(F.col("has_capacity"))
    splits = spark.read.parquet(args.splits_path)
    joined = snippets.join(F.broadcast(splits), on="car", how="inner")

    if args.mode == "train":
        train_raw = joined.filter(F.col("split") == "train")
        train_feat = extract_features(train_raw).select("capacity", *feature_cols).cache()
        n_rows = train_feat.count()

        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="capacity",
            maxIter=80,
            maxDepth=6 if not args.include_mileage else 5,
            stepSize=0.08,
            maxMemoryInMB=64,
            seed=42,
        )
        model = Pipeline(stages=[assembler, gbt]).fit(train_feat)
        model.write().overwrite().save(args.model_path)
        train_feat.unpersist()
        print(f"[TRAIN COMPLETE] Rows={n_rows} | Features={len(feature_cols)} | Saved={args.model_path} | Time={time.time()-t0:.2f}s")

    elif args.mode == "score":
        test_raw = joined.filter(F.col("split") == "test")
        test_feat = extract_features(test_raw)
        model = PipelineModel.load(args.model_path)
        preds = model.transform(test_feat)

        ev_rmse = RegressionEvaluator(labelCol="capacity", predictionCol="prediction", metricName="rmse")
        snippet_rmse = ev_rmse.evaluate(preds)

        fleet_summary = (
            preds.groupBy("car")
            .agg(
                F.count("*").alias("charging_sessions"),
                F.round(F.mean("capacity"), 2).alias("actual_ah"),
                F.round(F.mean("prediction"), 2).alias("estimated_ah"),
            )
            .withColumn("actual_soh_pct", F.round((F.col("actual_ah") / F.lit(NOMINAL_CAPACITY_AH)) * 100.0, 1))
            .withColumn("estimated_soh_pct", F.round((F.col("estimated_ah") / F.lit(NOMINAL_CAPACITY_AH)) * 100.0, 1))
            .withColumn("error_pct", F.round(F.abs(F.col("estimated_soh_pct") - F.col("actual_soh_pct")), 1))
            .withColumn(
                "state_of_health",
                F.when(
                    F.col("estimated_soh_pct") >= 94.0,
                    F.concat(F.col("estimated_soh_pct"), F.lit("% - Excelenta (Ca noua)"))
                ).when(
                    F.col("estimated_soh_pct") >= 91.5,
                    F.concat(F.col("estimated_soh_pct"), F.lit("% - Buna (Uzura normala)"))
                ).otherwise(
                    F.concat(F.col("estimated_soh_pct"), F.lit("% - Atentie (Baterie uzata)"))
                )
            )
            .orderBy("estimated_soh_pct")
        )

        fleet_summary.coalesce(1).write.mode("overwrite").option("header", True).csv(args.output_path)
        print(f"\n[RAPORT SANATATE BATERII FLOTA] (Capacitate nominala noua: {NOMINAL_CAPACITY_AH} Ah | Timp: {time.time()-t0:.2f}s)")
        fleet_summary.select(
            "car", "charging_sessions", "actual_soh_pct", "estimated_soh_pct", "error_pct", "state_of_health"
        ).show(15, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
