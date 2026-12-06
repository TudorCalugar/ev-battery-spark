# Step 9 — Production Batch Pipeline via spark-submit

## Overview (src/pipeline_spark_submit.py)
To make the workflow cluster-ready (YARN, Kubernetes, or Spark Standalone), we unified feature extraction, training, and fleet batch scoring into a parameterized CLI application launched via spark-submit:

- --mode train: Reads Parquet snippets + broadcast vehicle splits, computes the 25 charging-only physical/statistical features (or 26 with --include-mileage), fits the tuned GBT Regressor, and persists the PipelineModel artifact.
- --mode score: Loads the persisted PipelineModel, transforms unseen vehicle charging sessions end-to-end, evaluates snippet-level RMSE (1.5636 A*h), and exports a fleet health summary CSV (results/fleet_health_report) classifying each vehicle (HEALTHY, MODERATE_WEAR, DEGRADED_ALERT).

## Example spark-submit Execution
    spark-submit \
      --master "local[*]" \
      --driver-memory 6g \
      --conf spark.sql.shuffle.partitions=12 \
      src/pipeline_spark_submit.py \
      --mode score \
      --model-path results/best_charging_only_model \
      --output-path results/fleet_health_report
