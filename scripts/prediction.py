import argparse
import sys
from pyspark.ml import PipelineModel
import mlflow
import mlflow.spark

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

sys.path.append("/opt/spark/work-dir")

from ETL.configs.configs import (
    GOLD_TEST_PATH,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True)
    return parser.parse_args()


def create_spark_session():
    return (
        SparkSession.builder
        .appName("Fraud Detection Batch Prediction")
        .getOrCreate()
    )
def to_s3a_path(path):
    return path.replace("s3://", "s3a://")

def get_latest_model_uri():
    model_path_file = "/opt/spark/work-dir/latest_spark_model_path.txt"

    with open(model_path_file, "r") as f:
        model_path = f.read().strip()

    return model_path



def run_batch_prediction(run_date: str, model_uri: str):
    spark = create_spark_session()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # test_path = GOLD_TEST_PATH.replace("{run_date}", run_date)
    test_path = to_s3a_path(
    GOLD_TEST_PATH.format(run_date=run_date)
    )

    print("Reading gold test dataset:")
    print(test_path)

    df = spark.read.parquet(test_path)

    label_col = "isfraud"

    print("Loading Spark ML pipeline model from S3:")
    print(model_uri)
    model = PipelineModel.load(model_uri)


    print("Running Spark batch predictions...")

    predictions = model.transform(df)

    predictions = predictions.withColumn(
        label_col,
        col(label_col).cast("double")
    )

    predictions = predictions.withColumn(
        "fraud_probability",
        vector_to_array(col("probability"))[1],
    )

    roc_evaluator = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol="fraud_probability",
        metricName="areaUnderROC",
    )

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol="fraud_probability",
        metricName="areaUnderPR",
    )

    print("Some predictions and probabilities:")
    predictions.select(
        "probability",
        "prediction"
    ).show(5, truncate=False)

    roc_auc = roc_evaluator.evaluate(predictions)
    pr_auc = pr_evaluator.evaluate(predictions)

    print("=" * 50)
    print("ROC-AUC:")
    print(roc_auc)

    print("=" * 50)
    print("PR-AUC:")
    print(pr_auc)

    print("=" * 50)
    print("Confusion Matrix:")
    confusion = (
        predictions
        .groupBy(label_col, "prediction")
        .count()
        .orderBy(label_col, "prediction")
    )
    confusion.show()

    metrics = {
        "tp": predictions.filter((col(label_col) == 1) & (col("prediction") == 1)).count(),
        "tn": predictions.filter((col(label_col) == 0) & (col("prediction") == 0)).count(),
        "fp": predictions.filter((col(label_col) == 0) & (col("prediction") == 1)).count(),
        "fn": predictions.filter((col(label_col) == 1) & (col("prediction") == 0)).count(),
    }

    tp = metrics["tp"]
    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    print("=" * 50)
    print("Classification Metrics:")
    print(f"Accuracy:  {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall:    {recall}")
    print(f"F1:        {f1}")

    with mlflow.start_run(run_name=f"spark_batch_prediction_{run_date}"):
        mlflow.log_param("run_date", run_date)
        mlflow.log_param("model_uri", model_uri)
        mlflow.log_param("test_path", test_path)

        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("tp", tp)
        mlflow.log_metric("tn", tn)
        mlflow.log_metric("fp", fp)
        mlflow.log_metric("fn", fn)

    print("Prediction metrics logged to MLflow.")

    spark.stop()


if __name__ == "__main__":
    args = parse_args()
    model_uri = get_latest_model_uri()
    run_batch_prediction(
        run_date=args.run_date,
        model_uri=model_uri,
    )