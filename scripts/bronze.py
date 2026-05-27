from pathlib import Path
import sys
import boto3
from boto3.s3.transfer import TransferConfig
import sys
sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    AWS_REGION,
    BRONZE_RAW_PREFIX,
    S3_BUCKET_NAME,
    LOCAL_RAW_DATA_PATH,
)


s3_client = boto3.client("s3", region_name=AWS_REGION)

transfer_config = TransferConfig(
    multipart_threshold=8 * 1024 * 1024,
    multipart_chunksize=8 * 1024 * 1024,
    max_concurrency=4,
    use_threads=True,
)


def progress_callback(bytes_amount):
    progress_callback.uploaded += bytes_amount
    mb = progress_callback.uploaded / (1024 * 1024)
    sys.stdout.write(f"\rUploaded: {mb:.2f} MB")
    sys.stdout.flush()


progress_callback.uploaded = 0


def upload_raw_files_to_bronze():
    local_raw_path = Path(LOCAL_RAW_DATA_PATH)

    if not local_raw_path.exists():
        raise FileNotFoundError(f"Local raw path does not exist: {local_raw_path}")

    print("\nStarting Bronze upload...")
    print(f"Local raw path : {local_raw_path}")
    print(f"S3 bucket      : {S3_BUCKET_NAME}")
    print(f"S3 prefix      : {BRONZE_RAW_PREFIX}\n")

    csv_files = list(local_raw_path.glob("*.csv"))

    print(f"CSV files found: {len(csv_files)}")
    for f in csv_files:
        print(f" - {f.name}")

    uploaded_count = 0

    for file_path in csv_files:
        if not file_path.is_file():
            continue

        relative_path = file_path.relative_to(local_raw_path)
        s3_key = f"{BRONZE_RAW_PREFIX}/{relative_path}"

        print("\nUploading:")
        print(f"LOCAL: {file_path}")
        print(f"S3   : s3://{S3_BUCKET_NAME}/{s3_key}")

        progress_callback.uploaded = 0

        s3_client.upload_file(
            Filename=str(file_path),
            Bucket=S3_BUCKET_NAME,
            Key=s3_key,
            Config=transfer_config,
            Callback=progress_callback,
        )

        uploaded_count += 1
        print("\nFinished file.")

    print("=" * 60)
    print("Upload Complete.")
    print(f"Total Files Uploaded: {uploaded_count}")
    print("=" * 60)


if __name__ == "__main__":
    upload_raw_files_to_bronze()