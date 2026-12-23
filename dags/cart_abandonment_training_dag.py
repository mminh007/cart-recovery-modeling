"""Airflow DAG 2: Versioned Tabular ML Training Orchestration, Quality Gates & MLflow Lineage.

Coordinates model training execution on a chosen preprocessed dataset version
(either auto-triggered by cart_abandon_data_pipeline or selected manually via UI Param),
isolates model outputs & checkpoints per version, evaluates blocking Quality Gates,
and records dataset lineage in MLflow.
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


def _resolve_training_context(context: dict[str, Any]) -> dict[str, Any]:
    from src.utils.data_versioning import (
        coerce_bool,
        extract_airflow_param,
        pull_task_xcom,
        read_lineage_manifest,
        resolve_preprocess_version,
    )

    xcom_data = pull_task_xcom(context, "verify_processed_features")
    if xcom_data and "preprocess_version" in xcom_data and "preprocess_dir" in xcom_data:
        return xcom_data

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    requested = extract_airflow_param(
        context, "preprocess_version", env_key="PREPROCESS_VERSION", default="latest"
    )
    force_retrain = coerce_bool(
        extract_airflow_param(context, "force_retrain", env_key="FORCE_RETRAIN", default=False),
        default=False,
    )
    preprocess_version, preprocess_dir = resolve_preprocess_version(data_root, str(requested))
    manifest = read_lineage_manifest(preprocess_dir)
    return {
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
        "raw_version": manifest.get("raw_version"),
        "data_lineage_run_id": manifest.get("data_mlflow_run_id"),
        "force_retrain": force_retrain,
    }


def task_verify_processed_features(**context: Any) -> dict[str, Any]:
    """Sync available versions, verify 6 required Parquet tables, and read lineage manifest."""
    from src.utils.data_versioning import (
        _normalize_preprocess_name,
        coerce_bool,
        extract_airflow_param,
        read_lineage_manifest,
        resolve_preprocess_version,
        sync_airflow_variables,
    )
    from src.utils.storage import count_tabular_records

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    sync_airflow_variables(data_root, init_auto_trigger_default=None)

    requested = extract_airflow_param(
        context, "preprocess_version", env_key="PREPROCESS_VERSION", default="latest"
    )
    force_retrain = coerce_bool(
        extract_airflow_param(context, "force_retrain", env_key="FORCE_RETRAIN", default=False),
        default=False,
    )
    pull_from_hf = coerce_bool(
        extract_airflow_param(
            context,
            "pull_preprocessed_from_hf",
            env_key="PULL_PREPROCESSED_FROM_HF",
            default=False,
        ),
        default=False,
    )

    req_str = str(requested or "latest").strip() or "latest"
    try:
        preprocess_version, preprocess_dir = resolve_preprocess_version(data_root, req_str)
    except FileNotFoundError:
        if not pull_from_hf or req_str.lower() == "latest":
            raise
        from src.utils.hf_hub import pull_preprocessed_dataset_from_hf

        normalized_version = _normalize_preprocess_name(req_str)
        pull_res = pull_preprocessed_dataset_from_hf(
            data_root=data_root / "processed",
            preprocess_version=normalized_version,
        )
        if pull_res.get("status") != "downloaded":
            raise FileNotFoundError(
                f"Preprocess version '{normalized_version}' not found locally under "
                f"{data_root / 'processed'}, and HuggingFace pull did not complete "
                f"(status={pull_res.get('status')!r}, reason={pull_res.get('reason')!r})."
            )
        preprocess_version, preprocess_dir = resolve_preprocess_version(
            data_root, normalized_version
        )

    ml_dir = preprocess_dir / "ml"
    manifest = read_lineage_manifest(preprocess_dir)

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
                f"Missing processed table {fpath}. Run 'cart_abandon_data_pipeline' for '{preprocess_version}' first."
            )
        counts[fname] = count_tabular_records(fpath)

    raw_version = manifest.get("raw_version")
    data_lineage_run_id = manifest.get("data_mlflow_run_id")
    return {
        **counts,
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
        "raw_version": raw_version,
        "data_lineage_run_id": data_lineage_run_id,
        "data_mlflow_run_id": data_lineage_run_id,
        "force_retrain": force_retrain,
    }


def task_train_tabular_models(**context: Any) -> dict[str, Any]:
    """Train all 5 independent Tabular ML models on the chosen preprocess version."""
    from src.training.pipeline_runner import TrainingConfig, run_training_pipeline

    repo_root = _get_repo_root()
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    ctx = _resolve_training_context(context)

    preprocess_version = str(ctx["preprocess_version"])
    preprocess_dir = Path(ctx["preprocess_dir"])
    ml_dir = preprocess_dir / "ml"
    version_model_dir = model_root / preprocess_version

    cfg = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=version_model_dir,
        checkpoint_dir=version_model_dir / "checkpoints",
        schema_path=repo_root / "configs" / "feature_schema.yaml",
        enable_mlflow=True,
        metrics_output_path=ml_dir / "latest_eval_metrics.json",
        raw_version=ctx.get("raw_version"),
        preprocess_version=preprocess_version,
        data_lineage_run_id=ctx.get("data_lineage_run_id"),
        force_retrain=bool(ctx.get("force_retrain", False)),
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
        "model_root": str(version_model_dir),
        "preprocess_version": preprocess_version,
        "raw_version": ctx.get("raw_version"),
    }


def task_evaluate_quality_gates(**context: Any) -> dict[str, Any]:
    """Check model evaluation report for the target preprocess version against blocking gates."""
    from src.evaluation.ml_metrics import check_all_quality_gates

    ctx = _resolve_training_context(context)
    metrics_file = Path(ctx["preprocess_dir"]) / "ml" / "latest_eval_metrics.json"
    if not metrics_file.exists():
        return {
            "status": "awaiting_sprint2_training_metrics",
            "path": str(metrics_file),
            "preprocess_version": ctx["preprocess_version"],
        }

    metrics_payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    return check_all_quality_gates(metrics_payload, raise_on_blocking_failure=True)


def task_publish_models_to_hf(**context: Any) -> dict[str, Any]:
    """Upload quality-gate-passing model artifacts to HuggingFace Hub (safe with trigger_rule=all_done)."""
    from src.utils.data_versioning import read_lineage_manifest, write_lineage_manifest
    from src.utils.hf_hub import publish_version_models_to_hf

    dag_run = context.get("dag_run")
    get_ti = getattr(dag_run, "get_task_instance", None)
    if callable(get_ti):
        verify_ti = get_ti("verify_processed_features")
        ti_state = getattr(verify_ti, "state", None)
        if verify_ti is not None and ti_state != "success":
            return {
                "status": "skipped",
                "reason": f"upstream_verify_{ti_state}",
                "uploaded_models": [],
                "skipped_failed_gate_models": [],
            }

    repo_root = _get_repo_root()
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    try:
        ctx = _resolve_training_context(context)
    except FileNotFoundError as exc:
        return {
            "status": "skipped",
            "reason": str(exc),
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    preprocess_version = str(ctx["preprocess_version"])
    preprocess_dir = Path(ctx["preprocess_dir"])
    version_model_dir = model_root / preprocess_version

    if not version_model_dir.is_dir():
        return {
            "status": "skipped",
            "reason": f"model_version_dir_not_found: {version_model_dir}",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    metrics_file = preprocess_dir / "ml" / "latest_eval_metrics.json"
    if not metrics_file.exists():
        return {
            "status": "skipped",
            "reason": f"missing_eval_metrics: {metrics_file}",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    evaluated_models = json.loads(metrics_file.read_text(encoding="utf-8"))
    manifest = read_lineage_manifest(preprocess_dir)
    publish_res = publish_version_models_to_hf(
        model_version_dir=version_model_dir,
        preprocess_version=preprocess_version,
        evaluated_models=evaluated_models,
        lineage_manifest=manifest,
    )
    if publish_res.get("status") != "skipped":
        write_lineage_manifest(
            preprocess_dir,
            {
                **manifest,
                "hf_models_publish": publish_res,
            },
        )
    return publish_res


try:
    from airflow import DAG  # type: ignore[import-not-found]
    from airflow.models.param import Param  # type: ignore[import-not-found]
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
        description="Verify versioned processed features, train 5 ML models, and enforce MLflow Quality Gates",
        schedule=None,
        start_date=datetime(2026, 1, 1),
        catchup=False,
        params={
            "preprocess_version": Param(
                "latest",
                type="string",
                title="Preprocess Dataset Version",
                description="Version folder under data/processed/ (e.g. 'latest', 'Abadon_data_preprocess_v0', or 'v0'). Check Airflow Variable AVAILABLE_PREPROCESS_VERSIONS.",
            ),
            "force_retrain": Param(
                False,
                type="boolean",
                title="Force Retrain (Ignore Checkpoints)",
                description="Reset checkpoints for this preprocess version and retrain all 5 models from scratch.",
            ),
            "pull_preprocessed_from_hf": Param(
                False,
                type="boolean",
                title="Pull Preprocessed Dataset from HuggingFace",
                description="Download the requested preprocess version from HF_DATASET_REPO_ID if missing locally.",
            ),
        },
        tags=["cart-abandonment", "ml-training", "mlflow", "versioned-lineage"],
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
        t_publish_hf = PythonOperator(
            task_id="publish_models_to_hf",
            python_callable=task_publish_models_to_hf,
            trigger_rule="all_done",
        )

        t_check_features >> t_train_models >> t_quality_gates >> t_publish_hf
except ImportError:
    dag = None
