from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PROJECT_DIR = "/opt/airflow/project"
DATA_URL = "https://disk.yandex.ru/d/XPthmNk_pqEDaQ"


def validate_model_artifact() -> None:
    from pathlib import Path
    import pickle

    model_path = Path(PROJECT_DIR) / "models" / "model.bin"
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Model artifact is missing or empty: {model_path}")
    with model_path.open("rb") as f:
        model = pickle.load(f)
    if not getattr(model, "global_items", None):
        raise ValueError("Trained model does not contain global recommendation candidates")


with DAG(
    dag_id="ecommerce_recommender_retraining",
    description="Weekly retraining pipeline for e-commerce recommendation model",
    start_date=datetime(2025, 1, 1),
    schedule_interval="0 3 * * 1",
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "ml-team",
        "retries": 1,
        "retry_delay": timedelta(minutes=10),
    },
    tags=["recommendations", "ecommerce", "mlflow"],
) as dag:
    install_project = BashOperator(
        task_id="install_project_dependencies",
        bash_command=f"cd {PROJECT_DIR} && pip install -r requirements.txt && pip install -e .",
    )

    download_data = BashOperator(
        task_id="download_dataset",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"python scripts/download_data.py --url '{DATA_URL}' --output data/raw/archive.zip --extract-dir data/raw"
        ),
    )

    train_model = BashOperator(
        task_id="train_and_log_model",
        env={"PYTHONPATH": f"{PROJECT_DIR}/src", "MLFLOW_TRACKING_URI": "http://mlflow:5000"},
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "python -m ecommerce_rec.train "
            "--events data/raw/events.csv "
            "--item-properties data/raw/item_properties.csv "
            "--model-out models/model.bin "
            "--validation-days 14 "
            "--max-eval-users 5000 "
            "--mlflow-uri ${MLFLOW_TRACKING_URI} "
            "--experiment-name ecommerce-recommendations-airflow"
        ),
    )

    validate_artifact = PythonOperator(
        task_id="validate_model_artifact",
        python_callable=validate_model_artifact,
    )

    install_project >> download_data >> train_model >> validate_artifact
