import random
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, IntegerType, StringType


def main():
    spark = (
        SparkSession.builder
        .appName("EVBattery_VehicleSplit")
        .master("local[*]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "12")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # Read only metadata columns (columnar pruning in Parquet)
    df = spark.read.parquet("data/parquet/snippets").select("car", "has_capacity", "capacity")

    labelled_cars_df = (
        df.filter(F.col("has_capacity"))
        .groupBy("car")
        .agg(
            F.count("*").alias("labelled_snippets"),
            F.mean("capacity").alias("mean_cap"),
        )
        .orderBy("car")
    )

    cars = [row["car"] for row in labelled_cars_df.collect()]
    print(f"Total vehicles with capacity labels: {len(cars)}")

    rng = random.Random(42)
    rng.shuffle(cars)

    n = len(cars)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    split_rows = []
    for idx, car_id in enumerate(cars):
        if idx < n_train:
            split_name = "train"
        elif idx < n_train + n_val:
            split_name = "val"
        else:
            split_name = "test"
        split_rows.append((int(car_id), split_name))

    schema = StructType([
        StructField("car", IntegerType(), nullable=False),
        StructField("split", StringType(), nullable=False),
    ])
    splits_df = spark.createDataFrame(split_rows, schema=schema)

    out_path = "data/parquet/vehicle_splits"
    splits_df.write.mode("overwrite").parquet(out_path)
    print(f"Saved vehicle split mapping to {out_path}")

    # Verify balance across train / val / test
    summary = (
        df.filter(F.col("has_capacity"))
        .join(splits_df, on="car", how="inner")
        .groupBy("split")
        .agg(
            F.countDistinct("car").alias("vehicles"),
            F.count("*").alias("labelled_snippets"),
            F.round(F.mean("capacity"), 3).alias("mean_capacity"),
            F.round(F.stddev("capacity"), 3).alias("std_capacity"),
            F.round(F.min("capacity"), 3).alias("min_capacity"),
            F.round(F.max("capacity"), 3).alias("max_capacity"),
        )
        .orderBy("split")
    )
    summary.show()
    spark.stop()


if __name__ == "__main__":
    main()
