"""BAN6800 Module 3 (Sprint 1): Apache Airflow Orchestration DAG
for Instagram Format-Normalized Virality Pipeline.

Defines a native Airflow DAG graph (with local sequential CLI fallback via
`--run-local` so reviewers can verify full execution in lightweight environments).
"""
import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "gx"))

from data_pipeline import run_end_to_end_pipeline
from fairness_audit import run_bias_detection_suite
from run_validation_suite import run_validation_suite

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False


DEFAULT_ARGS = {
    "owner": "carlos_esguerra",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def task_run_etl(**context):
    return run_end_to_end_pipeline(write_staging_parquet=False)


def task_validate_gx(**context):
    res = run_validation_suite()
    if not res["success"]:
        raise ValueError(f"Great Expectations contract failed: {res['statistics']}")
    return res["statistics"]


def task_bias_audit(**context):
    return run_bias_detection_suite()


if AIRFLOW_AVAILABLE:
    with DAG(
        dag_id="instagram_virality_m3_pipeline",
        default_args=DEFAULT_ARGS,
        description="BAN6800 Module 3 ETL, PII Anonymization, GX Validation & Bias Detection DAG",
        schedule="@weekly",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["ban6800", "module3", "instagram", "governance"],
    ) as dag:
        t1_etl = PythonOperator(task_id="etl_dedup_loo_anonymize", python_callable=task_run_etl)
        t2_gx = PythonOperator(task_id="great_expectations_validation", python_callable=task_validate_gx)
        t3_bias = PythonOperator(task_id="representation_bias_detection", python_callable=task_bias_audit)
        t1_etl >> t2_gx >> t3_bias


def run_local_dag():
    """Execute the exact DAG task dependency chain sequentially in local Python."""
    print("[DAG 1/3] Running etl_dedup_loo_anonymize ...")
    etl_res = task_run_etl()
    print("[DAG 2/3] Running great_expectations_validation ...")
    gx_res = task_validate_gx()
    print("[DAG 3/3] Running representation_bias_detection ...")
    bias_res = task_bias_audit()
    print("DAG COMPLETED:", {"final_rows": etl_res["final_rows"], "gx": gx_res, "bias_dims": len(bias_res["dimensions"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BAN6800 Module 3 Pipeline DAG")
    parser.add_argument("--run-local", action="store_true", help="Execute DAG tasks sequentially locally")
    args = parser.parse_args()
    if args.run_local:
        run_local_dag()
    else:
        print(f"DAG 'instagram_virality_m3_pipeline' loaded (AIRFLOW_AVAILABLE={AIRFLOW_AVAILABLE}). Pass --run-local to execute.")
