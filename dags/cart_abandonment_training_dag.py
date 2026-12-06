"""Airflow DAG 2: Tabular ML Training Orchestration, Quality Gates & MLflow Registry.

Coordinates model training execution (local worker, remote Colab artifact sync, or cloud runner),
evaluates against blocking Quality Gates, and promotes qualifying models in MLflow Registry.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

_DEFAULT_REPO_ROOT = Path(os.getenv("REPO_ROOT", str(Path(__file__).resolve().parents[1])))
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))


def _get_repo_root() -> Path:
    return Path(os.getenv("REPO_ROOT", str(_DEFAULT_REPO_ROOT)))


def task_verify_processed_features(**context: Any) -> dict[str, int]:
    """Verify all required processed feature tables exist before starting training."""
    from src.utils.storage import read_tabular_records

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    ml_dir = data_root / "processed" / "ml"
    required = [
        "intent_train.parquet",
        "intent_eval.parquet",
        "churn_train.parquet",
        "uplift_train.parquet",
        "channel_train.parquet",
        "timing_train.parquet",
    ]
    counts: dict[str, int] = {}
    for fname in required:
        fpath = ml_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing processed table {fpath}. Run 'cart_abandon_data_pipeline' first."
            )
        counts[fname] = len(read_tabular_records(fpath))
    return counts


def task_train_tabular_models(**context: Any) -> dict[str, Any]:
    """Train all 5 independent Tabular ML models, export metrics, and log runs to MLflow."""
    from src.training.pipeline_runner import TrainingConfig, run_training_pipeline

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    ml_dir = data_root / "processed" / "ml"

    cfg = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=model_root,
        checkpoint_dir=ml_dir / "checkpoints",
        schema_path=repo_root / "configs" / "feature_schema.yaml",
        enable_mlflow=True,
        metrics_output_path=ml_dir / "latest_eval_metrics.json",
    )
    summary = run_training_pipeline(cfg)
    model_results = summary.get("models", {})
    failed = [
        name for name, info in model_results.items() if info.get("status") == "failed"
    ]
    if failed:
        raise RuntimeError(
            f"Tabular ML training failed for models: {failed} — {model_results}"
        )

    return {
        "completed_models": list(model_results.keys()),
        "metrics_file": str(ml_dir / "latest_eval_metrics.json"),
        "model_root": str(model_root),
    }


def task_evaluate_quality_gates(**context: Any) -> dict[str, Any]:
    """Check model evaluation report (from local run or synced Colab run) against blocking gates."""
    from src.evaluation.ml_metrics import check_all_quality_gates

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    metrics_file = data_root / "processed" / "ml" / "latest_eval_metrics.json"
    if not metrics_file.exists():
        return {"status": "awaiting_sprint2_training_metrics", "path": str(metrics_file)}

    metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    return check_all_quality_gates(metrics_payload, raise_on_blocking_failure=True)


try:
    from airflow import DAG  # type: ignore[import-not-found]
    from airflow.operators.python import PythonOperator  # type: ignore[import-not-found]

    DEFAULT_ARGS = {
        "owner": "cart-abandon-mlops",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="cart_abandon_ml_training",
        default_args=DEFAULT_ARGS,
        description="Verify processed features, train 5 ML models, and enforce MLflow Quality Gates",
        schedule=None,
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["cart-abandonment", "ml-training", "mlflow"],
    ) as dag:
        t_check_features = PythonOperator(
            task_id="verify_processed_features",
            python_callable=task_verify_processed_features,
        )
        t_train_models = PythonOperator(
            task_id="train_tabular_models",
            python_callable=task_train_tabular_models,
        )
        t_quality_gates = PythonOperator(
            task_id="evaluate_quality_gates",
            python_callable=task_evaluate_quality_gates,
        )

        t_check_features >> t_train_models >> t_quality_gates
except ImportError:
    dag = None
