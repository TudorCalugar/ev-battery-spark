import json
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator


FULL_FEATURES = [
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

CHARGING_ONLY_FEATURES = [c for c in FULL_FEATURES if c != "mileage"]


def eval_metrics(pred_df, label_col="capacity", pred_col="prediction"):
    out = {}
    for m in ["rmse", "mae", "r2"]:
        ev = RegressionEvaluator(labelCol=label_col, predictionCol=pred_col, metricName=m)
        out[m] = round(float(ev.evaluate(pred_df)), 4)
    return out


def fit_and_eval(train_df, eval_df, feature_cols, model_type, params):
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    if model_type == "rf":
        est = RandomForestRegressor(
            featuresCol="features",
            labelCol="capacity",
            numTrees=params["numTrees"],
            maxDepth=params["maxDepth"],
            maxMemoryInMB=64,
            seed=42,
        )
    else:
        est = GBTRegressor(
            featuresCol="features",
            labelCol="capacity",
            maxIter=params["maxIter"],
            maxDepth=params["maxDepth"],
            stepSize=params["stepSize"],
            maxMemoryInMB=64,
            seed=42,
        )
    t0 = time.time()
    model = Pipeline(stages=[assembler, est]).fit(train_df)
    train_s = round(time.time() - t0, 2)
    preds = model.transform(eval_df)
    metrics = eval_metrics(preds)
    return model, preds, metrics, train_s


def main():
    spark = (
        SparkSession.builder
        .appName("EVBattery_TuningAndErrorAnalysis")
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "12")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet("data/parquet/features")
    train_df = df.filter(F.col("split") == "train").cache()
    val_df = df.filter(F.col("split") == "val").cache()
    test_df = df.filter(F.col("split") == "test").cache()

    print(f"Split sizes -> Train: {train_df.count()} | Val: {val_df.count()} | Test: {test_df.count()}")

    report = {"val_tuning": {"charging_only": [], "full_features": []}}

    # --- 1. Tuning on VAL: Charging-Only (no mileage) ---
    print("\n=== 1. TUNING ON VAL: CHARGING-ONLY FEATURES (25 features, no mileage) ===")
    charging_configs = [
        ("rf", {"numTrees": 50, "maxDepth": 8}),
        ("gbt", {"maxIter": 50, "maxDepth": 5, "stepSize": 0.1}),
        ("gbt", {"maxIter": 80, "maxDepth": 6, "stepSize": 0.08}),
    ]
    best_chg_rmse = float("inf")
    best_chg_cfg = None
    for mtype, cfg in charging_configs:
        _, _, metrics, sec = fit_and_eval(train_df, val_df, CHARGING_ONLY_FEATURES, mtype, cfg)
        entry = {"model": mtype, "params": cfg, "train_time_s": sec, "val_metrics": metrics}
        report["val_tuning"]["charging_only"].append(entry)
        print(f"  {mtype.upper():3s} {cfg} ({sec}s) -> Val: {metrics}")
        if metrics["rmse"] < best_chg_rmse:
            best_chg_rmse = metrics["rmse"]
            best_chg_cfg = (mtype, cfg)

    # --- 2. Tuning on VAL: Full Features (with mileage) ---
    print("\n=== 2. TUNING ON VAL: FULL FEATURES (26 features, with mileage) ===")
    full_configs = [
        ("rf", {"numTrees": 50, "maxDepth": 8}),
        ("gbt", {"maxIter": 50, "maxDepth": 5, "stepSize": 0.1}),
        ("gbt", {"maxIter": 80, "maxDepth": 5, "stepSize": 0.08}),
        ("gbt", {"maxIter": 80, "maxDepth": 6, "stepSize": 0.08}),
    ]
    best_full_rmse = float("inf")
    best_full_cfg = None
    for mtype, cfg in full_configs:
        _, _, metrics, sec = fit_and_eval(train_df, val_df, FULL_FEATURES, mtype, cfg)
        entry = {"model": mtype, "params": cfg, "train_time_s": sec, "val_metrics": metrics}
        report["val_tuning"]["full_features"].append(entry)
        print(f"  {mtype.upper():3s} {cfg} ({sec}s) -> Val: {metrics}")
        if metrics["rmse"] < best_full_rmse:
            best_full_rmse = metrics["rmse"]
            best_full_cfg = (mtype, cfg)

    # --- 3. Final Single Evaluation on Held-Out TEST Set ---
    print("\n=== 3. FINAL EVALUATION ON UNSEEN TEST SET (15 vehicles, 58,338 snippets) ===")
    train_mean = float(train_df.select(F.mean("capacity")).collect()[0][0])
    test_baseline_metrics = eval_metrics(test_df.withColumn("prediction", F.lit(train_mean)))

    chg_model, chg_test_preds, chg_test_metrics, _ = fit_and_eval(
        train_df, test_df, CHARGING_ONLY_FEATURES, best_chg_cfg[0], best_chg_cfg[1]
    )
    full_model, full_test_preds, full_test_metrics, _ = fit_and_eval(
        train_df, test_df, FULL_FEATURES, best_full_cfg[0], best_full_cfg[1]
    )

    chg_model.write().overwrite().save("results/best_charging_only_model")
    full_model.write().overwrite().save("results/best_full_gbt_model")

    report["test_final"] = {
        "mean_baseline": test_baseline_metrics,
        "best_charging_only": {
            "model": best_chg_cfg[0],
            "params": best_chg_cfg[1],
            "test_metrics": chg_test_metrics,
        },
        "best_full_features": {
            "model": best_full_cfg[0],
            "params": best_full_cfg[1],
            "test_metrics": full_test_metrics,
        },
    }

    print(f"  Mean Baseline (Test)        -> {test_baseline_metrics}")
    print(f"  Best Charging-Only (Test)   -> {chg_test_metrics} | {best_chg_cfg}")
    print(f"  Best Full Features (Test)   -> {full_test_metrics} | {best_full_cfg}")

    # --- 4. Error Analysis on TEST Set (Charging-Only vs Full Model) ---
    for label, preds_df in [("CHARGING-ONLY", chg_test_preds), ("FULL FEATURES", full_test_preds)]:
        print(f"\n=== 4. ERROR ANALYSIS BY CAPACITY REGIME — {label} (TEST SET) ===")
        err_df = (
            preds_df
            .withColumn("error", F.col("prediction") - F.col("capacity"))
            .withColumn("abs_error", F.abs(F.col("error")))
            .withColumn("sq_error", F.pow(F.col("error"), 2))
            .withColumn(
                "cap_regime",
                F.when(F.col("capacity") < 38.0, "1_degraded (<38 Ah)")
                 .when(F.col("capacity") <= 42.0, "2_normal (38-42 Ah)")
                 .otherwise("3_high (>42 Ah)")
            )
        )

        regime_rows = (
            err_df.groupBy("cap_regime")
            .agg(
                F.count("*").alias("snippets"),
                F.round(F.sqrt(F.mean("sq_error")), 4).alias("rmse"),
                F.round(F.mean("abs_error"), 4).alias("mae"),
                F.round(F.mean("error"), 4).alias("bias"),
            )
            .orderBy("cap_regime")
            .collect()
        )
        key_prefix = "charging_only" if label == "CHARGING-ONLY" else "full_features"
        report[f"{key_prefix}_error_by_regime"] = [r.asDict() for r in regime_rows]
        for r in regime_rows:
            print(f"  {r['cap_regime']:22s} | n={r['snippets']:6d} | RMSE={r['rmse']:.4f} | MAE={r['mae']:.4f} | Bias={r['bias']:+.4f}")

        veh_rows = (
            err_df.groupBy("car")
            .agg(
                F.count("*").alias("snippets"),
                F.round(F.mean("capacity"), 3).alias("actual_mean_cap"),
                F.round(F.mean("prediction"), 3).alias("pred_mean_cap"),
                F.round(F.sqrt(F.mean("sq_error")), 3).alias("snippet_rmse"),
                F.round(F.abs(F.mean("prediction") - F.mean("capacity")), 3).alias("veh_mean_abs_err"),
            )
            .orderBy(F.desc("snippet_rmse"))
            .collect()
        )
        report[f"{key_prefix}_test_vehicles"] = [r.asDict() for r in veh_rows]
        veh_rmse = (sum((r["pred_mean_cap"] - r["actual_mean_cap"]) ** 2 for r in veh_rows) / len(veh_rows)) ** 0.5
        report[f"{key_prefix}_vehicle_level_rmse"] = round(veh_rmse, 4)
        print(f"  -> Vehicle-level aggregated RMSE ({label}, 15 cars): {veh_rmse:.4f} A*h")

    with open("results/tuning_and_test_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved full report to results/tuning_and_test_metrics.json")

    train_df.unpersist()
    val_df.unpersist()
    test_df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
