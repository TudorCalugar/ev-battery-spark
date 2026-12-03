import json
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator


FEATURE_COLS = [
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


def evaluate_predictions(pred_df, label_col="capacity", pred_col="prediction"):
    metrics = {}
    for metric_name in ["rmse", "mae", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol=label_col, predictionCol=pred_col, metricName=metric_name
        )
        metrics[metric_name] = round(float(evaluator.evaluate(pred_df)), 4)
    return metrics


def main():
    spark = (
        SparkSession.builder
        .appName("EVBattery_Baselines")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "12")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet("data/parquet/features")
    train_df = df.filter(F.col("split") == "train").cache()
    val_df = df.filter(F.col("split") == "val").cache()

    n_train = train_df.count()
    n_val = val_df.count()
    print(f"Loaded features -> Train rows: {n_train} | Val rows: {n_val}")

    results = {}

    # 1. Trivial Mean Baseline (predict train mean on val)
    train_mean = float(train_df.select(F.mean("capacity")).collect()[0][0])
    mean_pred_df = val_df.withColumn("prediction", F.lit(train_mean))
    results["mean_baseline"] = {
        "train_mean_ah": round(train_mean, 4),
        "val_metrics": evaluate_predictions(mean_pred_df),
    }
    print(f"\n[1] Mean Baseline (pred = {train_mean:.3f} A*h) -> Val: {results['mean_baseline']['val_metrics']}")

    # Assemble feature vector
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")

    # 2. Random Forest Regressor
    t0 = time.time()
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="capacity",
        numTrees=50,
        maxDepth=8,
        seed=42,
    )
    rf_pipeline = Pipeline(stages=[assembler, rf])
    rf_model = rf_pipeline.fit(train_df)
    rf_time = round(time.time() - t0, 2)
    rf_val_preds = rf_model.transform(val_df)
    results["random_forest"] = {
        "params": {"numTrees": 50, "maxDepth": 8},
        "train_time_s": rf_time,
        "val_metrics": evaluate_predictions(rf_val_preds),
    }
    print(f"[2] Random Forest ({rf_time}s) -> Val: {results['random_forest']['val_metrics']}")

    # 3. Gradient-Boosted Trees (GBT) Regressor
    t0 = time.time()
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="capacity",
        maxIter=50,
        maxDepth=5,
        stepSize=0.1,
        seed=42,
    )
    gbt_pipeline = Pipeline(stages=[assembler, gbt])
    gbt_model = gbt_pipeline.fit(train_df)
    gbt_time = round(time.time() - t0, 2)
    gbt_val_preds = gbt_model.transform(val_df)
    results["gbt"] = {
        "params": {"maxIter": 50, "maxDepth": 5, "stepSize": 0.1},
        "train_time_s": gbt_time,
        "val_metrics": evaluate_predictions(gbt_val_preds),
    }
    print(f"[3] GBT Regressor ({gbt_time}s) -> Val: {results['gbt']['val_metrics']}")

    # Top 10 feature importances from GBT and RF
    rf_imp = list(zip(FEATURE_COLS, rf_model.stages[-1].featureImportances.toArray()))
    gbt_imp = list(zip(FEATURE_COLS, gbt_model.stages[-1].featureImportances.toArray()))
    rf_imp.sort(key=lambda x: x[1], reverse=True)
    gbt_imp.sort(key=lambda x: x[1], reverse=True)

    results["top_features_rf"] = [(k, round(float(v), 4)) for k, v in rf_imp[:10]]
    results["top_features_gbt"] = [(k, round(float(v), 4)) for k, v in gbt_imp[:10]]

    print("\nTop 10 Features (Random Forest):")
    for feat, score in results["top_features_rf"]:
        print(f"  {feat:24s}: {score:.4f}")

    print("\nTop 10 Features (GBT):")
    for feat, score in results["top_features_gbt"]:
        print(f"  {feat:24s}: {score:.4f}")

    with open("results/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved metrics to results/baseline_metrics.json")

    train_df.unpersist()
    val_df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
