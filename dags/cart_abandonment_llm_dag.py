"""Airflow DAG 3: Version-Aware Independent LLM SFT (QLoRA) & DPO Alignment Pipeline.

Completely decoupled from the Tabular ML training DAG. Reads grounded Vietnamese
product catalog from the selected preprocessed dataset version, builds SFT + DPO
datasets, runs SFT + DPO stages (`smoke` on local CPU Docker or `qlora` on GPU workers),
logs version-tagged runs to MLflow, and enforces zero-hallucination safety gates.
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


def _resolve_llm_context(context: dict[str, Any]) -> dict[str, Any]:
    from src.utils.data_versioning import (
        extract_airflow_param,
        pull_task_xcom,
        read_lineage_manifest,
        resolve_preprocess_version,
    )

    xcom_data = pull_task_xcom(context, "build_llm_datasets")
    if xcom_data and "preprocess_version" in xcom_data and "preprocess_dir" in xcom_data:
        return xcom_data

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    requested = extract_airflow_param(
        context, "preprocess_version", env_key="PREPROCESS_VERSION", default="latest"
    )
    preprocess_version, preprocess_dir = resolve_preprocess_version(data_root, str(requested))
    manifest = read_lineage_manifest(preprocess_dir)
    return {
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
        "raw_version": manifest.get("raw_version"),
    }


def task_build_llm_datasets(**context: Any) -> dict[str, Any]:
    """Build grounded Vietnamese SFT train/eval JSONLs and DPO preference pairs."""
    from src.llm_finetune.data_builder import build_sft_and_dpo_datasets
    from src.utils.data_versioning import (
        extract_airflow_param,
        read_lineage_manifest,
        resolve_preprocess_version,
    )

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    requested = extract_airflow_param(
        context, "preprocess_version", env_key="PREPROCESS_VERSION", default="latest"
    )
    preprocess_version, preprocess_dir = resolve_preprocess_version(data_root, str(requested))
    manifest = read_lineage_manifest(preprocess_dir)

    llm_dir = preprocess_dir / "llm"
    catalog_path = llm_dir / "vietnamese_catalog.jsonl"

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Missing {catalog_path}. Run 'cart_abandon_data_pipeline' for '{preprocess_version}' first."
        )

    max_combinations = int(os.getenv("LLM_MAX_COMBINATIONS", "128"))
    summary = build_sft_and_dpo_datasets(
        catalog_jsonl=catalog_path,
        output_dir=llm_dir,
        max_combinations=max_combinations,
    )
    return {
        **summary,
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
        "raw_version": manifest.get("raw_version"),
    }


def task_run_sft_finetune(**context: Any) -> dict[str, Any]:
    """Execute QLoRA SFT stage (`smoke` on CPU Docker or `qlora` on GPU worker)."""
    from src.llm_finetune.runner import run_sft_stage

    repo_root = _get_repo_root()
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    ctx = _resolve_llm_context(context)
    preprocess_version = str(ctx["preprocess_version"])
    preprocess_dir = Path(ctx["preprocess_dir"])

    mode = os.getenv("LLM_EXECUTION_MODE", "smoke")
    sft_cfg = Path(
        os.getenv("LLM_SFT_CONFIG", str(repo_root / "configs" / "llm" / "sft_qwen2.5_7b.yaml"))
    )

    return run_sft_stage(
        sft_config_path=sft_cfg,
        mode=mode,
        enable_mlflow=True,
        llm_data_dir=preprocess_dir / "llm",
        model_root=model_root / preprocess_version,
        raw_version=ctx.get("raw_version"),
        preprocess_version=preprocess_version,
    )


def task_run_dpo_alignment(**context: Any) -> dict[str, Any]:
    """Execute DPO preference alignment stage on top of the SFT adapter."""
    from src.llm_finetune.runner import run_dpo_stage

    repo_root = _get_repo_root()
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    ctx = _resolve_llm_context(context)
    preprocess_version = str(ctx["preprocess_version"])
    preprocess_dir = Path(ctx["preprocess_dir"])
    llm_dir = preprocess_dir / "llm"

    mode = os.getenv("LLM_EXECUTION_MODE", "smoke")
    dpo_cfg = Path(
        os.getenv("LLM_DPO_CONFIG", str(repo_root / "configs" / "llm" / "dpo_config.yaml"))
    )

    return run_dpo_stage(
        dpo_config_path=dpo_cfg,
        mode=mode,
        enable_mlflow=True,
        metrics_output_path=llm_dir / "llm_eval_metrics.json",
        llm_data_dir=llm_dir,
        model_root=model_root / preprocess_version,
        raw_version=ctx.get("raw_version"),
        preprocess_version=preprocess_version,
    )


def task_evaluate_llm_gates(**context: Any) -> dict[str, Any]:
    """Enforce zero-hallucination, tone compliance, and channel character-limit gates."""
    from src.llm_finetune.runner import check_llm_quality_gates

    ctx = _resolve_llm_context(context)
    metrics_file = Path(ctx["preprocess_dir"]) / "llm" / "llm_eval_metrics.json"
    if not metrics_file.exists():
        raise FileNotFoundError(
            f"Missing LLM evaluation metrics at {metrics_file}. Run DPO stage first."
        )

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    return check_llm_quality_gates(metrics, raise_on_failure=True)


def task_publish_llm_to_hf(**context: Any) -> dict[str, Any]:
    """Upload fine-tuned LLM adapter artifacts to HuggingFace Hub (skipped in smoke mode)."""
    from src.utils.data_versioning import read_lineage_manifest, write_lineage_manifest
    from src.utils.hf_hub import publish_version_models_to_hf

    repo_root = _get_repo_root()
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    ctx = _resolve_llm_context(context)
    preprocess_version = str(ctx["preprocess_version"])
    preprocess_dir = Path(ctx["preprocess_dir"])
    version_model_dir = model_root / preprocess_version
    mode = os.getenv("LLM_EXECUTION_MODE", "smoke")

    manifest = read_lineage_manifest(preprocess_dir)
    ml_metrics_file = preprocess_dir / "ml" / "latest_eval_metrics.json"
    evaluated_models = (
        json.loads(ml_metrics_file.read_text(encoding="utf-8"))
        if ml_metrics_file.exists()
        else {}
    )
    publish_res = publish_version_models_to_hf(
        model_version_dir=version_model_dir,
        preprocess_version=preprocess_version,
        evaluated_models=evaluated_models,
        lineage_manifest=manifest,
        execution_mode=mode,
    )
    if publish_res.get("status") == "uploaded":
        write_lineage_manifest(
            preprocess_dir,
            {
                **manifest,
                "hf_llm_publish": publish_res,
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
        dag_id="cart_abandon_llm_finetune",
        default_args=DEFAULT_ARGS,
        description="Independent Vietnamese LLM SFT (QLoRA) + DPO alignment & safety gates",
        schedule=None,
        start_date=datetime(2026, 1, 1),
        catchup=False,
        params={
            "preprocess_version": Param(
                "latest",
                type="string",
                title="Preprocess Dataset Version",
                description="Version folder under data/processed/ (e.g. 'latest', 'Abadon_data_preprocess_v0', or 'v0').",
            ),
        },
        tags=["cart-abandonment", "llm-finetune", "sft", "dpo", "mlflow", "versioned-lineage"],
    ) as dag:
        t_build_ds = PythonOperator(
            task_id="build_llm_datasets",
            python_callable=task_build_llm_datasets,
        )
        t_sft = PythonOperator(
            task_id="run_sft_finetune",
            python_callable=task_run_sft_finetune,
        )
        t_dpo = PythonOperator(
            task_id="run_dpo_alignment",
            python_callable=task_run_dpo_alignment,
        )
        t_llm_gates = PythonOperator(
            task_id="evaluate_llm_gates",
            python_callable=task_evaluate_llm_gates,
        )
        t_publish_llm_hf = PythonOperator(
            task_id="publish_llm_to_hf",
            python_callable=task_publish_llm_to_hf,
        )

        t_build_ds >> t_sft >> t_dpo >> t_llm_gates >> t_publish_llm_hf
except ImportError:
    dag = None
