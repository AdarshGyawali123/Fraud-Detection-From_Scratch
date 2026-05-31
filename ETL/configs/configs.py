from pathlib import Path
from datetime import date
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

MLFLOW_EXPERIMENT_NAME = "fraud_detection_baseline_xgboost"
MLFLOW_TRACKING_URI = "https://dagshub.com/gyawaliadarsh/Fraud-Detection-From_Scratch.mlflow"
MLFLOW_TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME")
MLFLOW_TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD")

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


BRONZE_RAW_PREFIX = (
    f"{BRONZE_PREFIX}/raw_ingested_at={{run_date}}"
)

BRONZE_RAW_PATH = s3_uri(BRONZE_RAW_PREFIX)

TRAIN_TRANSACTION_PATH = s3_uri(
    f"{BRONZE_RAW_PREFIX}/train_transaction.csv"
)

TRAIN_IDENTITY_PATH = s3_uri(
    f"{BRONZE_RAW_PREFIX}/train_identity.csv"
)

SILVER_JOINED_TRAIN_PATH = (
    f"s3://{S3_BUCKET_NAME}/"
    f"{SILVER_PREFIX}/transaction_identity_joined/"
    "version={run_date}/train.parquet"
)

GOLD_PATH = (
    f"s3://{S3_BUCKET_NAME}/"
    f"{GOLD_PREFIX}/final_dataset/"
    "version={run_date}/gold.parquet"
)
GOLD_TRAIN_PATH = (
    f"s3://{S3_BUCKET_NAME}/"
    f"{GOLD_PREFIX}/final_dataset/"
    "version={run_date}/train.parquet"
)

GOLD_TEST_PATH = (
    f"s3://{S3_BUCKET_NAME}/"
    f"{GOLD_PREFIX}/final_dataset/"
    "version={run_date}/test.parquet"
)

MODEL_ARTIFACT_PATH = s3_uri(
    f"{MODEL_PREFIX}/baseline_xgboost/version={{run_date}}/model.pkl"
)

BATCH_PREDICTION_PATH = s3_uri(
    f"{PREDICTION_PREFIX}/batch_predictions/version={{run_date}}/predictions.parquet"
)


def resolve_path(path_template: str, run_date: str) -> str:
    return path_template.format(run_date=run_date)


if __name__ == "__main__":
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATASET_VERSION:", DATASET_VERSION)
    print("S3_BUCKET_NAME:", S3_BUCKET_NAME)
    print("SILVER_JOINED_TRAIN_PATH:", SILVER_JOINED_TRAIN_PATH)
    print("GOLD_TRAIN_PATH:", GOLD_TRAIN_PATH)