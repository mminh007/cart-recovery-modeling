"""Airflow DAG 3: Independent LLM SFT (QLoRA) & DPO Alignment Pipeline.

Completely decoupled from the Tabular ML training DAG. Builds grounded Vietnamese
SFT instruction data and DPO chosen/rejected preference pairs from the product catalog,
runs SFT + DPO stages (`smoke` on local CPU Docker or `qlora` on GPU workers),
logs runs & adapter manifests to MLflow, and enforces zero-hallucination safety gates.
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


def task_build_llm_datasets(**context: Any) -> dict[str, Any]:
    """Build grounded Vietnamese SFT train/eval JSONLs and DPO preference pairs."""
    from src.llm_finetune.data_builder import build_sft_and_dpo_datasets

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    llm_dir = data_root / "processed" / "llm"
    catalog_path = llm_dir / "vietnamese_catalog.jsonl"

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Missing {catalog_path}. Run 'cart_abandon_data_pipeline' first."
        )

    max_combinations = int(os.getenv("LLM_MAX_COMBINATIONS", "128"))
    return build_sft_and_dpo_datasets(
        catalog_jsonl=catalog_path,
        output_dir=llm_dir,
        max_combinations=max_combinations,
    )


def task_run_sft_finetune(**context: Any) -> dict[str, Any]:
    """Execute QLoRA SFT stage (`smoke` on CPU Docker or `qlora` on GPU worker)."""
    from src.llm_finetune.runner import run_sft_stage

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    mode = os.getenv("LLM_EXECUTION_MODE", "smoke")
    sft_cfg = Path(
        os.getenv("LLM_SFT_CONFIG", str(repo_root / "configs" / "llm" / "sft_qwen2.5_7b.yaml"))
    )

    return run_sft_stage(
        sft_config_path=sft_cfg,
        mode=mode,
        enable_mlflow=True,
        llm_data_dir=data_root / "processed" / "llm",
        model_root=model_root,
    )


def task_run_dpo_alignment(**context: Any) -> dict[str, Any]:
    """Execute DPO preference alignment stage on top of the SFT adapter."""
    from src.llm_finetune.runner import run_dpo_stage

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    model_root = Path(os.getenv("MODEL_ROOT", str(repo_root / "models")))
    llm_dir = data_root / "processed" / "llm"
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
        model_root=model_root,
    )


def task_evaluate_llm_gates(**context: Any) -> dict[str, Any]:
    """Enforce zero-hallucination, tone compliance, and channel character-limit gates."""
    from src.llm_finetune.runner import check_llm_quality_gates

    repo_root = _get_repo_root()
    data_root = Path(os.getenv("DATA_ROOT", str(repo_root / "data")))
    metrics_file = data_root / "processed" / "llm" / "llm_eval_metrics.json"
    if not metrics_file.exists():
        raise FileNotFoundError(
            f"Missing LLM evaluation metrics at {metrics_file}. Run DPO stage first."
        )

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    return check_llm_quality_gates(metrics, raise_on_failure=True)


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
        dag_id="cart_abandon_llm_finetune",
        default_args=DEFAULT_ARGS,
        description="Independent Vietnamese LLM SFT (QLoRA) + DPO alignment & safety gates",
        schedule=None,
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["cart-abandonment", "llm-finetune", "sft", "dpo", "mlflow"],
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

        t_build_ds >> t_sft >> t_dpo >> t_llm_gates
except ImportError:
    dag = None
