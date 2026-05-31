import sys
import time
import argparse

from pyspark.sql import SparkSession
from pyspark.sql.window import Window
from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    count,
    avg,
    max as spark_max,
)

sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    SILVER_JOINED_TRAIN_PATH,
    GOLD_PATH,
)


def log_progress(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def create_spark_session():
    return (
        SparkSession.builder
        .appName("Fraud Detection Feature Engineering")
        .getOrCreate()
    )


def to_s3a_path(path):
    return path.replace("s3://", "s3a://")


def add_rolling_features(df):
    log_progress("Adding offline rolling-window features")

    df = df.withColumn("transactiondt", col("transactiondt").cast("long"))
    df = df.withColumn("transactionamt", col("transactionamt").cast("double"))
    df = df.withColumn("card1", col("card1").cast("long"))

    window_5min = (
        Window
        .partitionBy("card1")
        .orderBy("transactiondt")
        .rangeBetween(-300, 0)
    )

    df = (
        df
        .withColumn("txn_count_5min", count("*").over(window_5min))
        .withColumn("amount_sum_5min", spark_sum("transactionamt").over(window_5min))
        .withColumn("avg_amount_5min", avg("transactionamt").over(window_5min))
        .withColumn("max_amount_5min", spark_max("transactionamt").over(window_5min))
    )

    return df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True)
    return parser.parse_args()


def run_feature_engineering(run_date: str):
    log_progress("Starting Spark feature engineering")
    log_progress(f"Run date={run_date}")

    silver_path = to_s3a_path(
        SILVER_JOINED_TRAIN_PATH.format(run_date=run_date)
    )

    gold_path = to_s3a_path(
        GOLD_PATH.format(run_date=run_date)
    )

    log_progress(f"Reading silver data from {silver_path}")
    log_progress(f"Writing gold data to {gold_path}")

    spark = create_spark_session()

    df = spark.read.parquet(silver_path)

    total_rows = df.count()
    distinct_rows = df.dropDuplicates().count()

    log_progress(f"Total rows={total_rows}")
    log_progress(f"Distinct rows={distinct_rows}")
    log_progress(f"Duplicate rows={total_rows - distinct_rows}")

    log_progress("Checking duplicate transaction IDs")

    unique_transaction_ids = (
        df.select("transactionid")
        .distinct()
        .count()
    )

    log_progress(f"Unique transaction IDs={unique_transaction_ids}")
    log_progress(f"Duplicate transaction IDs={total_rows - unique_transaction_ids}")

    log_progress("Dropping duplicate rows")
    df = df.dropDuplicates()

    target_col = "isfraud"
    id_col = "transactionid"

    df = add_rolling_features(df)

    feature_cols = [
        c for c in df.columns
        if c not in [target_col, id_col]
    ]

    string_cols = [
        field.name
        for field in df.schema.fields
        if field.dataType.simpleString() == "string"
        and field.name in feature_cols
    ]

    numeric_cols = [
        c for c in feature_cols
        if c not in string_cols
    ]

    log_progress(f"String columns={len(string_cols)}")
    log_progress(f"Numeric columns={len(numeric_cols)}")

    low_cardinality_cols = []
    high_cardinality_cols = []

    log_progress("Checking cardinality for string columns")

    for c in string_cols:
        unique_count = df.select(c).distinct().count()

        if unique_count < 10:
            low_cardinality_cols.append(c)
        else:
            high_cardinality_cols.append(c)

        log_progress(f"{c}: unique_count={unique_count}")

    log_progress(f"Low-cardinality string columns kept={low_cardinality_cols}")
    log_progress(f"High-cardinality string columns dropped={high_cardinality_cols}")

    if high_cardinality_cols:
        log_progress("Dropping high-cardinality string columns")
        df = df.drop(*high_cardinality_cols)

    log_progress("Filling nulls in low-cardinality string columns")

    for c in low_cardinality_cols:
        if c in df.columns:
            df = df.fillna({c: "unknown"})

    remaining_numeric_cols = [
        c for c in numeric_cols
        if c in df.columns
    ]

    log_progress("Filling nulls in numeric columns")

    if remaining_numeric_cols:
        df = df.fillna(
            0,
            subset=remaining_numeric_cols
        )

    log_progress("Dropping ID column from Gold dataset")

    if id_col in df.columns:
        df_gold = df.drop(id_col)
    else:
        df_gold = df

    log_progress("Gold schema preview")
    df_gold.printSchema()

    log_progress(f"Writing gold data to {gold_path}")

    (
        df_gold
        .write
        .mode("overwrite")
        .parquet(gold_path)
    )

    log_progress("Gold write complete")

    spark.stop()

    log_progress("Spark feature engineering finished")


if __name__ == "__main__":
    args = parse_args()
    run_feature_engineering(args.run_date)