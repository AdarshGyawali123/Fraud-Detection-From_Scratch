from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

PROJECT_ROOT = "/opt/airflow/project"

PYTHONPATH_EXPORT = f"export PYTHONPATH=$PYTHONPATH:{PROJECT_ROOT}"


default_args = {
    "owner": "adarsh",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


with DAG(
    dag_id="fraud_batch_pipeline_dag",
    default_args=default_args,
    description="Batch ML pipeline for fraud detection: bronze → silver → features → train → predict",
    start_date=datetime(2026, 5, 23),
    schedule=None,
    catchup=False,
    params={"dataset_version": "2026-05-24"},
    tags=["fraud_detection", "batch_pipeline", "mlops"],
) as dag:

    # bronze_task = BashOperator(
    #     task_id="bronze_ingestion",
    #     bash_command=f"""
    #     cd {PROJECT_ROOT} &&
    #     {PYTHONPATH_EXPORT} &&
    #     python3 scripts/bronze.py
    #     """,
    # )

        # silver_task = BashOperator(
        #     task_id="silver_preprocessing",
        #     bash_command=f"""
        #     cd {PROJECT_ROOT} &&
        #     {PYTHONPATH_EXPORT} &&
        #     python3 scripts/silver.py
        #     """,
        # )

    # feature_engineering_task = BashOperator(
    #     task_id="feature_engineering_gold",
    #     bash_command=f"""
    #     cd {PROJECT_ROOT} &&
    #     {PYTHONPATH_EXPORT} &&
    #     python3 scripts/feature_engineering.py --run-date {{{{ ds }}}}
    #     """,
    # )

    training_task = SparkSubmitOperator(
        task_id="train_baseline_model",
        conn_id="spark_default",
        application="/opt/airflow/project/scripts/train.py",
        application_args=[
            "--run-date",
            "{{ params.dataset_version }}",
        ],
      conf={
            "spark.executor.memory": "2g",
            "spark.driver.memory": "2g",
            "spark.executor.cores": "2",
            "spark.executor.instances": "2",
            "spark.cores.max": "4",

            "spark.pyspark.python": "python3",
            "spark.pyspark.driver.python": "python3",


            "spark.driverEnv.PYTHONPATH": "/opt/airflow/project",
            "spark.executorEnv.PYTHONPATH": "/opt/airflow/project",
            "spark.executorEnv.PYSPARK_PYTHON": "/usr/bin/python3",

            "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
            "spark.hadoop.fs.s3a.aws.credentials.provider": "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",

            "spark.jars.packages": (
                "org.apache.hadoop:hadoop-aws:3.3.4,"
                "com.amazonaws:aws-java-sdk-bundle:1.12.262"
            ),
        },
        env_vars={
            "PYTHONPATH": "/opt/airflow/project",
        },
        verbose=True,
    )

    prediction_task = BashOperator(
        task_id="batch_prediction",
        bash_command=f"""
        cd {PROJECT_ROOT} &&
        {PYTHONPATH_EXPORT} &&
        python3 scripts/prediction.py \
            --run-date {{{{ ds }}}} \
            --model-uri runs:/<RUN_ID>/model
        """,
    )

    (
        # bronze_task
        # silver_task
        # feature_engineering_task
        training_task
        >> prediction_task
    )