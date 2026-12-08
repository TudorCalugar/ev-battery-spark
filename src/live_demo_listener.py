import os
import shutil
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, ArrayType, DoubleType
from pyspark.ml import PipelineModel

NOMINAL_CAPACITY_AH = 43.0
LIVE_DIR = "data/live_test_inbox"
CKPT_DIR = "data/live_test_ckpt"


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


def main():
    shutil.rmtree(LIVE_DIR, ignore_errors=True)
    shutil.rmtree(CKPT_DIR, ignore_errors=True)
    os.makedirs(LIVE_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("EVBattery_LiveJSONStream")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    schema = StructType([
        StructField("car", StringType(), True),
        StructField("timestamp", ArrayType(DoubleType()), True),
        StructField("volt_avg", ArrayType(DoubleType()), True),
        StructField("volt_max", ArrayType(DoubleType()), True),
        StructField("volt_min", ArrayType(DoubleType()), True),
        StructField("current", ArrayType(DoubleType()), True),
        StructField("soc", ArrayType(DoubleType()), True),
        StructField("temp_max", ArrayType(DoubleType()), True),
        StructField("temp_min", ArrayType(DoubleType()), True),
    ])

    model = PipelineModel.load("results/best_charging_only_model")

    stream_df = (
        spark.readStream
        .schema(schema)
        .json(LIVE_DIR)
    )

    preds = model.transform(extract_features(stream_df))

    def show_live_result(batch_df, batch_id):
        if batch_df.isEmpty():
            return
        res = (
            batch_df
            .withColumn("estimated_ah", F.round("prediction", 2))
            .withColumn("soh_pct", F.round((F.col("prediction") / F.lit(NOMINAL_CAPACITY_AH)) * 100.0, 1))
            .withColumn(
                "state_of_health",
                F.when(F.col("soh_pct") >= 94.0, F.concat(F.col("soh_pct"), F.lit("% - Excelenta (Ca noua)")))
                 .when(F.col("soh_pct") >= 91.5, F.concat(F.col("soh_pct"), F.lit("% - Buna (Uzura normala)")))
                 .otherwise(F.concat(F.col("soh_pct"), F.lit("% - Atentie (Baterie uzata)")))
            )
            .select("car", "soc_start", "soc_end", "estimated_ah", "state_of_health")
        )
        print(f"\n>>> [TELEMETRIE PRIMITA IN TIMP REAL - Lot #{batch_id}] <<<")
        res.show(truncate=False)

    query = (
        preds.writeStream
        .foreachBatch(show_live_result)
        .option("checkpointLocation", CKPT_DIR)
        .trigger(processingTime="2 seconds")
        .start()
    )

    print("\n=====================================================================")
    print(" Spark Streaming este ACTIV si asculta sesiuni noi de incarcare...")
    print(" Ruleaza 'python demo_masina_noua.py' in al doilea terminal! (Ctrl+C stop)")
    print("=====================================================================\n")
    query.awaitTermination()


if __name__ == "__main__":
    main()
