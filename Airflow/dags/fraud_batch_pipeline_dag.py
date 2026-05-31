from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_ROOT = "/opt/spark/work-dir"
RUN_DATE = "{{ params.run_date }}"  # e.g. "2026-05-24"


default_args = {
    "owner": "adarsh",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


SPARK_SUBMIT_BASE = """
docker exec spark-master /opt/spark/bin/spark-submit
--master spark://spark-master:7077
--conf spark.driver.memory=2g
--conf spark.executor.memory=2g
--conf spark.executor.cores=2
--conf spark.cores.max=4
--conf spark.pyspark.python=python3
--conf spark.pyspark.driver.python=python3
"""


with DAG(
    dag_id="fraud_batch_pipeline_dag",
    default_args=default_args,
    description="Batch ML pipeline for fraud detection: bronze → silver → gold → train → evaluate",
    start_date=datetime(2026, 5, 23),
    schedule=None,
    catchup=False,
    params={"run_date": "2026-05-28"},
    tags=["fraud_detection", "batch_pipeline", "mlops"],
) as dag:

    # bronze_task = BashOperator(
    #     task_id="bronze_ingestion",
    #     bash_command=f"""
    #     docker exec spark-master python3 \
    #         {PROJECT_ROOT}/scripts/bronze.py \
    #         --run-date {RUN_DATE}
    #     """,
    # )

    # silver_task = BashOperator(
    #     task_id="silver_preprocessing",
    #     bash_command=f"""
    #     docker exec spark-master python3 \
    #         {PROJECT_ROOT}/scripts/silver.py \
    #         --run-date {RUN_DATE}
    #     """,
    # )

    feature_engineering_task = BashOperator(
        task_id="feature_engineering_gold",
        bash_command=f"""
        docker exec spark-master /opt/spark/bin/spark-submit \
            --master spark://spark-master:7077 \
            --conf spark.driver.memory=2g \
            --conf spark.executor.memory=2g \
            --conf spark.executor.cores=2 \
            --conf spark.cores.max=4 \
            --conf spark.pyspark.python=python3 \
            --conf spark.pyspark.driver.python=python3 \
            /opt/spark/work-dir/scripts/feature_engineering_spark.py \
            --run-date {RUN_DATE}
        """,
    )

    split_task = BashOperator(
    task_id="split_train_test",
    bash_command=f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 \
        --conf spark.driver.memory=2g \
        --conf spark.executor.memory=2g \
        --conf spark.executor.cores=2 \
        --conf spark.cores.max=4 \
        --conf spark.pyspark.python=python3 \
        --conf spark.pyspark.driver.python=python3 \
        /opt/spark/work-dir/scripts/split_train_test.py \
        --run-date {RUN_DATE}
    """,)

    training_task = BashOperator(
        task_id="train_baseline_model",
        bash_command=f"""
        docker exec spark-master /opt/spark/bin/spark-submit \
            --master spark://spark-master:7077 \
            --conf spark.driver.memory=2g \
            --conf spark.executor.memory=2g \
            --conf spark.executor.cores=2 \
            --conf spark.cores.max=4 \
            --conf spark.pyspark.python=python3 \
            --conf spark.pyspark.driver.python=python3 \
            /opt/spark/work-dir/scripts/train.py \
            --run-date {RUN_DATE}
        """,
    )


    prediction_task = BashOperator(
        task_id="batch_prediction",
        bash_command=f"""
        docker exec spark-master /opt/spark/bin/spark-submit \
            --master spark://spark-master:7077 \
            --conf spark.driver.memory=2g \
            --conf spark.executor.memory=2g \
            --conf spark.executor.cores=2 \
            --conf spark.cores.max=4 \
            --conf spark.pyspark.python=python3 \
            --conf spark.pyspark.driver.python=python3 \
            /opt/spark/work-dir/scripts/prediction.py \
            --run-date {RUN_DATE} 
        """,
    )

    # bronze_task >> silver_task >>    feature_engineering_task >>  split_task >> training_task 
feature_engineering_task >>  split_task >> training_task >> prediction_task