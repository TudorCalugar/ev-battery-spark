import tempfile
from pathlib import Path
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("EV-Battery-check").master("local[*]").getOrCreate()
print("Spark version:", spark.version)
print("Default parallelism:", spark.sparkContext.defaultParallelism)
spark.range(1_000_000).selectExpr("sum(id) as total").show()

# Parquet write/read test
path = Path(tempfile.gettempdir()) / "spark_parquet_test"
df = spark.range(1000).withColumnRenamed("id", "x")
df.write.mode("overwrite").parquet(path.as_uri())
print("Parquet rows read back:", spark.read.parquet(path.as_uri()).count())

spark.stop()