from pathlib import Path
from datetime import date
import os
from dotenv import load_dotenv


# Project root:
# ETL/configs/configs.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


MLFLOW_EXPERIMENT_NAME = "fraud_detection_baseline_xgboost"
MLFLOW_TRACKING_URI = "https://dagshub.com/gyawaliadarsh/Fraud-Detection-From_Scratch.mlflow"
MLFLOW_TRACKING_USERNAME=os.getenv("MLFLOW_TRACKING_USERNAME")
MLFLOW_TRACKING_PASSWORD=os.getenv("MLFLOW_TRACKING_PASSWORD")

if not MLFLOW_TRACKING_USERNAME or not MLFLOW_TRACKING_PASSWORD:
    raise ValueError("Missing MLflow Dagshub credentials")


AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")

if not S3_BUCKET_NAME:
    raise ValueError("S3_BUCKET_NAME is missing from environment or .env")


DATASET_VERSION = os.getenv(
    "DATASET_VERSION",
    os.getenv("DATA_VERSION", date.today().isoformat())
)


PROJECT_NAME = "fraud-detection"
DATASET_NAME = "ieee-cis"

LOCAL_RAW_DATA_PATH = PROJECT_ROOT / "Raw_data" / "ieee-fraud-detection"


BASE_PREFIX = f"{PROJECT_NAME}/{DATASET_NAME}"

BRONZE_PREFIX = f"{BASE_PREFIX}/02_bronze"
SILVER_PREFIX = f"{BASE_PREFIX}/03_silver"
GOLD_PREFIX = f"{BASE_PREFIX}/04_gold"
MODEL_PREFIX = f"{BASE_PREFIX}/06_models"
PREDICTION_PREFIX = f"{BASE_PREFIX}/07_predictions"


def s3_uri(prefix: str) -> str:
    return f"s3://{S3_BUCKET_NAME}/{prefix}"


# Bronze
BRONZE_RAW_PREFIX = (
    f"{BRONZE_PREFIX}/raw_ingested_at={DATASET_VERSION}"
)

BRONZE_RAW_PATH = s3_uri(BRONZE_RAW_PREFIX)

TRAIN_TRANSACTION_PATH = s3_uri(
    f"{BRONZE_RAW_PREFIX}/train_transaction.csv"
)

TRAIN_IDENTITY_PATH = s3_uri(
    f"{BRONZE_RAW_PREFIX}/train_identity.csv"
)


# Silver
SILVER_JOINED_PREFIX = (
    f"{SILVER_PREFIX}/transaction_identity_joined/version={DATASET_VERSION}"
)

SILVER_JOINED_TRAIN_PATH = s3_uri(
    f"{SILVER_JOINED_PREFIX}/train.parquet"
)


# Gold
GOLD_DATASET_PREFIX = (
    f"{GOLD_PREFIX}/final_dataset/version={DATASET_VERSION}"
)

# GOLD_TRAIN_PATH = s3_uri(
#     f"{GOLD_DATASET_PREFIX}/train.parquet"
# )

GOLD_TRAIN_PATH = "s3://icee-fraud-detection-dataset/fraud-detection/ieee-cis/04_gold/final_dataset/version={run_date}/train.parquet"

GOLD_TEST_PATH = s3_uri(
    f"{GOLD_DATASET_PREFIX}/test.parquet"
)


# Models
MODEL_ARTIFACT_PREFIX = (
    f"{MODEL_PREFIX}/baseline_xgboost/version={DATASET_VERSION}"
)

MODEL_ARTIFACT_PATH = s3_uri(
    f"{MODEL_ARTIFACT_PREFIX}/model.pkl"
)


# Predictions
BATCH_PREDICTION_PREFIX = (
    f"{PREDICTION_PREFIX}/batch_predictions/version={DATASET_VERSION}"
)

BATCH_PREDICTION_PATH = s3_uri(
    f"{BATCH_PREDICTION_PREFIX}/predictions.parquet"
)


if __name__ == "__main__":
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATASET_VERSION:", DATASET_VERSION)
    print("LOCAL_RAW_DATA_PATH:", LOCAL_RAW_DATA_PATH)
    print("BRONZE_RAW_PATH:", BRONZE_RAW_PATH)
    print("TRAIN_TRANSACTION_PATH:", TRAIN_TRANSACTION_PATH)
    print("TRAIN_IDENTITY_PATH:", TRAIN_IDENTITY_PATH)
    print("SILVER_JOINED_TRAIN_PATH:", SILVER_JOINED_TRAIN_PATH)
    print("GOLD_TRAIN_PATH:", GOLD_TRAIN_PATH)
    print("GOLD_TEST_PATH:", GOLD_TEST_PATH)
    print("MODEL_ARTIFACT_PATH:", MODEL_ARTIFACT_PATH)
    print("BATCH_PREDICTION_PATH:", BATCH_PREDICTION_PATH)