import argparse
import sys
import json
import tempfile
from pathlib import Path

import mlflow
from mlflow.models.signature import infer_signature

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from xgboost.spark import SparkXGBClassifier

sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    GOLD_TRAIN_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)


def to_s3a_path(path):
    return path.replace("s3://", "s3a://")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True)
    return parser.parse_args()


def create_spark_session():
    return (
        SparkSession.builder
        .appName("Fraud Detection XGBoost Training")
        .getOrCreate()
    )


tracking_params = {
    "num_workers": 2,
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "model_type": "SparkXGBClassifier",
    "metric_used_for_validation": "aucpr",
    "pipeline_type": "StringIndexer_OneHotEncoder_VectorAssembler_XGBoost",
}


def train_model(run_date: str):
    spark = create_spark_session()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    train_path = to_s3a_path(
        GOLD_TRAIN_PATH.replace("{run_date}", run_date)
    )

    print("Reading training data with Spark:")
    print(train_path)

    df_train = spark.read.parquet(train_path)

    label_col = "isfraud"

    if label_col not in df_train.columns:
        raise ValueError(
            f"Label column '{label_col}' not found. "
            f"Available columns: {df_train.columns}"
        )

    feature_cols = [
        c for c in df_train.columns
        if c != label_col
    ]

    string_cols = [
        field.name
        for field in df_train.schema.fields
        if field.dataType.simpleString() == "string"
        and field.name in feature_cols
    ]

    numeric_cols = [
        c for c in feature_cols
        if c not in string_cols
    ]

    print(f"Total feature columns: {len(feature_cols)}")
    print(f"String columns: {len(string_cols)}")
    print(f"Numeric columns: {len(numeric_cols)}")
    print("String columns:", string_cols)

    indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_idx",
            handleInvalid="keep",
        )
        for c in string_cols
    ]

    encoders = [
        OneHotEncoder(
            inputCol=f"{c}_idx",
            outputCol=f"{c}_ohe",
            handleInvalid="keep",
        )
        for c in string_cols
    ]

    encoded_cols = [
        f"{c}_ohe"
        for c in string_cols
    ]

    assembler_input_cols = numeric_cols + encoded_cols

    assembler = VectorAssembler(
        inputCols=assembler_input_cols,
        outputCol="features",
        handleInvalid="keep",
    )

    xgb = SparkXGBClassifier(
        features_col="features",
        label_col=label_col,
        num_workers=2,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    pipeline = Pipeline(
        stages=indexers + encoders + [assembler, xgb]
    )

    with mlflow.start_run(run_name=f"spark_xgboost_full_pipeline_{run_date}") as run:
        print("MLflow run_id:", run.info.run_id)

        mlflow.log_param("run_date", run_date)
        mlflow.log_param("train_path", train_path)
        mlflow.log_params(tracking_params)

        mlflow.log_param("num_feature_columns_before_encoding", len(feature_cols))
        mlflow.log_param("num_string_columns", len(string_cols))
        mlflow.log_param("num_numeric_columns", len(numeric_cols))
        mlflow.log_param("num_assembler_input_columns", len(assembler_input_cols))

        print("Training full Spark ML pipeline...")
        fitted_pipeline = pipeline.fit(df_train)

        print("Creating MLflow model signature...")

        sample_spark_input = df_train.select(feature_cols).limit(5)
        sample_input = sample_spark_input.toPandas()

        pred_sample = (
            fitted_pipeline
            .transform(sample_spark_input)
            .select("prediction")
            .toPandas()
        )

        signature = infer_signature(sample_input, pred_sample)

        print("Logging full Spark pipeline model to MLflow...")

        mlflow.spark.log_model(
            spark_model=fitted_pipeline,
            artifact_path="model",
            signature=signature,
            input_example=sample_input,
        )

        training_manifest = {
            "run_date": run_date,
            "train_path": train_path,
            "label_col": label_col,
            "feature_cols_before_encoding": feature_cols,
            "string_cols": string_cols,
            "numeric_cols": numeric_cols,
            "index_cols": [f"{c}_idx" for c in string_cols],
            "encoded_cols": encoded_cols,
            "assembler_input_cols": assembler_input_cols,
            "features_col": "features",
            "prediction_col": "prediction",
            "pipeline_stages": [
                "StringIndexer",
                "OneHotEncoder",
                "VectorAssembler",
                "SparkXGBClassifier",
            ],
            "mlflow_run_id": run.info.run_id,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            feature_columns_file = tmpdir / "feature_columns.json"
            feature_columns_file.write_text(
                json.dumps(feature_cols, indent=2)
            )

            assembler_columns_file = tmpdir / "assembler_input_columns.json"
            assembler_columns_file.write_text(
                json.dumps(assembler_input_cols, indent=2)
            )

            training_manifest_file = tmpdir / "training_manifest.json"
            training_manifest_file.write_text(
                json.dumps(training_manifest, indent=2)
            )

            input_schema_file = tmpdir / "model_input_schema.json"
            input_schema_file.write_text(
                df_train.select(feature_cols).schema.json()
            )

            mlflow.log_artifact(str(feature_columns_file), artifact_path="metadata")
            mlflow.log_artifact(str(assembler_columns_file), artifact_path="metadata")
            mlflow.log_artifact(str(training_manifest_file), artifact_path="metadata")
            mlflow.log_artifact(str(input_schema_file), artifact_path="metadata")

        model_output_path = (
            f"s3a://icee-fraud-detection-dataset/"
            f"fraud-detection/ieee-cis/models/"
            f"spark_xgboost_full_pipeline/run_date={run_date}"
        )

        print(f"Saving fitted pipeline to S3: {model_output_path}")

        fitted_pipeline.write().overwrite().save(model_output_path)

        mlflow.log_param("spark_model_path", model_output_path)

        with open("/opt/spark/work-dir/latest_spark_model_path.txt", "w") as f:
            f.write(model_output_path)

        print("Artifact URI:")
        print(mlflow.get_artifact_uri())

        print("Training complete.")

    spark.stop()


if __name__ == "__main__":
    args = parse_args()
    train_model(args.run_date)