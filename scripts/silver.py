import os
import time
import boto3
import pandas as pd
from urllib.parse import urlparse
import sys
sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    TRAIN_TRANSACTION_PATH,
    TRAIN_IDENTITY_PATH,
    SILVER_JOINED_TRAIN_PATH,
)


def log_progress(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_s3_path(s3_path):
    parsed = urlparse(s3_path)

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    return bucket, key


def upload_to_s3(local_file, s3_path):

    bucket, key = parse_s3_path(s3_path)

    log_progress("Uploading parquet to S3...")

    s3 = boto3.client("s3")

    s3.upload_file(
        Filename=local_file,
        Bucket=bucket,
        Key=key
    )

    log_progress("S3 upload complete")


def run_silver_preprocessing():

    log_progress("Reading transaction data...")

    train_transaction = pd.read_csv(
        TRAIN_TRANSACTION_PATH,
        low_memory=True
    )

    log_progress(
        f"Transaction loaded | Shape={train_transaction.shape}"
    )


    log_progress("Reading identity data...")

    train_identity = pd.read_csv(
        TRAIN_IDENTITY_PATH,
        low_memory=True
    )

    log_progress(
        f"Identity loaded | Shape={train_identity.shape}"
    )


    log_progress("Joining datasets...")

    df = train_transaction.merge(
        train_identity,
        on="TransactionID",
        how="left",
        copy=False
    )

    del train_transaction
    del train_identity


    log_progress(
        f"Join complete | Shape={df.shape}"
    )


    log_progress("Cleaning columns...")

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace("-", "_", regex=False)
    )

    df = df.drop_duplicates(
        subset=["transactionid"]
    )


    log_progress(
        f"After dedup | Shape={df.shape}"
    )


    local_parquet = "/tmp/train.parquet"

    log_progress("Writing parquet locally...")

    start = time.time()

    df.to_parquet(
        local_parquet,
        engine="pyarrow",
        index=False,
        compression="snappy"
    )

    elapsed = round(
        time.time() - start,
        2
    )

    log_progress(
        f"Local parquet written ({elapsed} sec)"
    )


    upload_to_s3(
        local_parquet,
        SILVER_JOINED_TRAIN_PATH
    )


    os.remove(local_parquet)

    log_progress("Temporary local file removed")
    log_progress("Silver preprocessing complete")


if __name__ == "__main__":
    run_silver_preprocessing()