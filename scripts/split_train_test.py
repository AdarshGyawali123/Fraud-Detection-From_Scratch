import argparse
import sys

import mlflow
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    GOLD_PATH,
    GOLD_TRAIN_PATH,
    GOLD_TEST_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)


def create_spark_session():
    return (
        SparkSession.builder
        .appName("Fraud Detection Train Test Split")
        .getOrCreate()
    )


def to_s3a_path(path: str) -> str:
    return path.replace("s3://", "s3a://")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True)
    return parser.parse_args()


def split_train_test(run_date: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    spark = create_spark_session()

    gold_path = to_s3a_path(
        GOLD_PATH.replace("{run_date}", run_date)
    )

    train_path = to_s3a_path(
        GOLD_TRAIN_PATH.replace("{run_date}", run_date)
    )

    test_path = to_s3a_path(
        GOLD_TEST_PATH.replace("{run_date}", run_date)
    )

    print("Reading gold data with Spark:")
    print(gold_path)

    df = spark.read.parquet(gold_path)

    split_col = "transactiondt"

    quantile_cutoff = df.approxQuantile(
        split_col,
        [0.8],
        0.001
    )[0]

    train_df = df.filter(col(split_col) <= quantile_cutoff)
    test_df = df.filter(col(split_col) > quantile_cutoff)

    print("Split column:", split_col)
    print("Quantile cutoff:", quantile_cutoff)
    print("Train rows:", train_df.count())
    print("Test rows:", test_df.count())

    print("Writing train dataset:")
    print(train_path)

    train_df.write.mode("overwrite").parquet(train_path)

    print("Writing test dataset:")
    print(test_path)

    test_df.write.mode("overwrite").parquet(test_path)

    with mlflow.start_run(run_name=f"train_test_split_{run_date}") as run:
        print("MLflow run_id:", run.info.run_id)

        mlflow.log_param("run_date", run_date)
        mlflow.log_param("gold_path", gold_path)
        mlflow.log_param("train_path", train_path)
        mlflow.log_param("test_path", test_path)
        mlflow.log_param("split_col", split_col)
        mlflow.log_param("split_quantile", 0.8)
        mlflow.log_param("quantile_cutoff", quantile_cutoff)

        mlflow.log_metric("train_rows", train_df.count())
        mlflow.log_metric("test_rows", test_df.count())

    spark.stop()


if __name__ == "__main__":
    args = parse_args()
    split_train_test(args.run_date)