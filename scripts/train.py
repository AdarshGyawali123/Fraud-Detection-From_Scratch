import argparse
import sys
import tempfile
from pathlib import Path
from pyspark.ml.linalg import VectorUDT
import mlflow
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from xgboost.spark import SparkXGBClassifier
from mlflow.models.signature import infer_signature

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
}



def train_model(run_date: str):
    spark = create_spark_session()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    gold_path = to_s3a_path(
        GOLD_TRAIN_PATH.replace("{run_date}", run_date)
    )

    print("Reading gold data with Spark:")
    print(gold_path)

    df = spark.read.parquet(gold_path)

    label_col = "isfraud"
    feature_cols = [c for c in df.columns if c != label_col]

    ## THis part is only for infering signature from mlflow model signature. We will not use this for training or prediction.
    vector_cols = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, VectorUDT)
    ]

    signature_cols = [
        c for c in feature_cols
        if c not in vector_cols
    ]
    ##-------------------------------------------

    assembler = VectorAssembler(
        inputCols=feature_cols,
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

    pipeline = Pipeline(stages=[assembler, xgb])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    with mlflow.start_run(run_name=f"spark_xgboost_{run_date}") as run:
        print("MLflow run_id:", run.info.run_id)

        mlflow.log_param("run_date", run_date)
        mlflow.log_param("gold_path", gold_path)
        mlflow.log_params(tracking_params)

        mlflow.log_param("num_feature_columns", len(feature_cols))

        print("Training Spark XGBoost pipeline...")
        fitted_pipeline = pipeline.fit(train_df)

        print("Creating MLflow model signature...")

        sample_spark_input = train_df.limit(5)

        sample_input = sample_spark_input.select(signature_cols).toPandas()
        print("Vector columns excluded from MLflow signature:")
        print(vector_cols)

        print("Feature columns used for MLflow signature:")
        print(feature_cols)

        pred_sample = (
            fitted_pipeline
            .transform(sample_spark_input)
            .select("prediction")
            .toPandas()
        )

        signature = infer_signature(sample_input, pred_sample)

        print("Logging Spark pipeline model to MLflow...")
        mlflow.spark.log_model(
            spark_model=fitted_pipeline,
            artifact_path="model",
            signature=signature,
            input_example=sample_input,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            feature_file = Path(tmpdir) / "feature_columns.txt"
            feature_file.write_text("\n".join(feature_cols))

            mlflow.log_artifact(
                str(feature_file),
                artifact_path="metadata"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            proof_file = Path(tmpdir) / "training_summary.txt"
            proof_file.write_text(
                f"Training completed for run_date={run_date}\n"
                f"Gold path={gold_path}\n"
                f"Run ID={run.info.run_id}\n"
                f"Number of feature columns={len(feature_cols)}\n"
            )

            mlflow.log_artifact(str(proof_file), artifact_path="metadata")

        print("Artifact URI:")
        print(mlflow.get_artifact_uri())

        print("Training complete.")

    spark.stop()


if __name__ == "__main__":
    args = parse_args()
    train_model(args.run_date)