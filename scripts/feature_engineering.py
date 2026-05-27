import gc
import time
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import csr_matrix
import boto3
from urllib.parse import urlparse
import sys
sys.path.append("/opt/spark/work-dir")


from ETL.configs.configs import (
    SILVER_JOINED_TRAIN_PATH,
    GOLD_TRAIN_PATH,
    GOLD_TEST_PATH,
)
def parse_s3_path(s3_path):
    parsed = urlparse(s3_path)

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    return bucket, key

def upload_to_s3(local_file, s3_path):

    bucket, key = parse_s3_path(s3_path)

    log_progress("Uploading parquet to S3 Gold...")

    s3 = boto3.client("s3")

    s3.upload_file(
        Filename=local_file,
        Bucket=bucket,
        Key=key
    )

    log_progress("S3 upload complete")


def log_progress(msg):
    print(
        f"[{time.strftime('%H:%M:%S')}] {msg}",
        flush=True
    )


def run_feature_engineering():

    log_progress("Reading silver data")

    df = pd.read_parquet(
        SILVER_JOINED_TRAIN_PATH
    )

    log_progress(
        f"Silver shape={df.shape}"
    )

    y = df["isfraud"]

    X = df.drop(
        ["isfraud", "transactionid"],
        axis=1
    )

    del df
    gc.collect()

    object_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    low_cardinality_cols = []
    high_cardinality_cols = []

    log_progress("Checking cardinality")

    for col in object_cols:

        unique_count = X[col].nunique()

        if unique_count < 10:
            low_cardinality_cols.append(col)
        else:
            high_cardinality_cols.append(col)

    log_progress(
        f"Low-card={len(low_cardinality_cols)} "
        f"| High-card={len(high_cardinality_cols)}"
    )

    X.drop(
        columns=high_cardinality_cols,
        inplace=True
    )

    gc.collect()

    log_progress(
        "Running one-hot encoding"
    )
    encoder = OneHotEncoder(
        sparse_output=True,
        handle_unknown="ignore"
    )
    encoded_sparse = encoder.fit_transform(
        X[low_cardinality_cols]    )    
    
    log_progress("Building sparse matrix")

    X_numeric = X.drop(
        columns=low_cardinality_cols
    )

    X_numeric = X_numeric.fillna(0)

    numeric_sparse = csr_matrix(
        X_numeric.to_numpy()
    )

    X_sparse = hstack(
        [
            numeric_sparse,
            encoded_sparse
        ],
        format="csr"
    )


    gc.collect()

    log_progress(
        f"Sparse matrix shape={X_sparse.shape}"
    )

    log_progress(
        f"Feature shape={X_sparse.shape}"
    )

    log_progress(
        "Splitting train/test"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_sparse,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    del X
    del y
    gc.collect()

    log_progress("Converting sparse matrix to dataframe")

    train_df = pd.DataFrame.sparse.from_spmatrix(
        X_train
    )

    train_df["isfraud"] = y_train.reset_index(
        drop=True
    )

    test_df = pd.DataFrame.sparse.from_spmatrix(
        X_test
    )

    test_df["isfraud"] = y_test.reset_index(
        drop=True
    )

    log_progress(
        "Writing train parquet"
    )

    train_df.to_parquet(
        "/tmp/train_gold.parquet",
        engine="pyarrow",
        index=False
    )

    log_progress(
        "Writing test parquet"
    )

    test_df.to_parquet(
        "/tmp/test_gold.parquet",
        engine="pyarrow",
        index=False
    )
    upload_to_s3(
    "/tmp/train_gold.parquet",
    GOLD_TRAIN_PATH
)

    upload_to_s3(
        "/tmp/test_gold.parquet",
        GOLD_TEST_PATH
    )

    log_progress(
        "Feature engineering complete"
    )


if __name__ == "__main__":
    run_feature_engineering()