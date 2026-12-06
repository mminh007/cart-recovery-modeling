"""Tests for Airflow DAG task callables, Quality Gate enforcement, and DVC/Docker configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from dags.cart_abandonment_data_dag import (
    task_ensure_raw_data,
    task_log_dataset_lineage_mlflow,
    task_run_feature_engineering,
    task_validate_raw_data,
)
from dags.cart_abandonment_llm_dag import (
    task_build_llm_datasets,
    task_evaluate_llm_gates,
    task_run_dpo_alignment,
    task_run_sft_finetune,
)
from dags.cart_abandonment_training_dag import (
    task_evaluate_quality_gates,
    task_train_tabular_models,
    task_verify_processed_features,
)
from src.evaluation.ml_metrics import check_all_quality_gates, compute_binary_auc_roc
from src.ml_models.base import BaseTabularTrainer


def test_airflow_dags_execute_end_to_end_with_demo_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(tmp_path / "mlruns"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("USE_SYNTHETIC_DEMO", "true")
    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    ingest_res = task_ensure_raw_data()
    assert "rees46" in ingest_res

    val_res = task_validate_raw_data()
    assert val_res["overall_passed"] is True

    feat_res = task_run_feature_engineering()
    assert len(feat_res["tables"]) == 10

    lineage_res = task_log_dataset_lineage_mlflow()
    assert int(lineage_res["experiments_count"]) == 7

    counts = task_verify_processed_features()
    assert counts["intent_train.parquet"] > 0

    gate_status = task_evaluate_quality_gates()
    assert gate_status["status"] == "awaiting_sprint2_training_metrics"


def test_quality_gates_blocking_vs_recommended() -> None:
    auc = compute_binary_auc_roc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert auc == 1.0

    passing_payload = {
        "intent_classifier": {"auc_roc": 0.84},
        "churn_predictor": {"auc_roc": 0.71},
        "uplift_model": {"auuc": 0.045},
        "timing_optimizer": {"c_index": 0.60},  # Below recommended, NOT blocking
    }
    res = check_all_quality_gates(passing_payload)
    assert res["all_blocking_passed"] is True
    assert res["models"]["churn_predictor"]["threshold"] == 0.70
    assert res["models"]["churn_predictor"]["passed"] is True
    assert res["models"]["timing_optimizer"]["passed"] is False

    failing_payload = {
        "intent_classifier": {"auc_roc": 0.72},  # Blocking failure (< 0.80)
        "churn_predictor": {"auc_roc": 0.68},    # Blocking failure (< 0.70)
    }
    with pytest.raises(RuntimeError, match="Blocking Quality Gate"):
        check_all_quality_gates(failing_payload, raise_on_blocking_failure=True)


def _make_stub_trainer(target_model_name: str) -> type[BaseTabularTrainer]:
    class _StubPassingTrainer(BaseTabularTrainer):
        def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
            super().__init__(target_model_name, schema_path=schema_path)

        def fit(self, train_records: list[dict], eval_records: list[dict]) -> dict[str, float]:
            self.validate_training_data(train_records)
            self.validate_eval_data(eval_records)
            return {
                "auc_roc": 0.85,
                "auuc": 0.05,
                "c_index": 0.70,
                "accuracy": 0.76,
            }

        def save_artifact(self, output_dir: str | Path) -> Path:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / "model.stub.json"
            out.write_text('{"ok": true}', encoding="utf-8")
            return out

    return _StubPassingTrainer


def test_ml_training_dag_and_llm_finetune_dag_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    model_root = tmp_path / "models"
    mlruns_root = tmp_path / "mlruns"

    monkeypatch.setenv("REPO_ROOT", str(repo_root))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("MODEL_ROOT", str(model_root))
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_root))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")
    monkeypatch.setenv("USE_SYNTHETIC_DEMO", "true")
    monkeypatch.setenv("LLM_EXECUTION_MODE", "smoke")

    # Simulate running from /opt/airflow outside REPO_ROOT (as in Docker Compose)
    work_dir = tmp_path / "airflow_workdir"
    work_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work_dir)

    # DAG 1: Data ingestion + validation + feature engineering + MLflow lineage
    task_ensure_raw_data()
    assert task_validate_raw_data()["overall_passed"] is True
    task_run_feature_engineering()
    lineage_res = task_log_dataset_lineage_mlflow()
    assert int(lineage_res["experiments_count"]) == 7

    # DAG 2: ML feature verification -> model training -> blocking Quality Gates
    monkeypatch.setattr(
        "src.training.pipeline_runner._import_trainer",
        _make_stub_trainer,
    )
    counts = task_verify_processed_features()
    assert counts["channel_train.parquet"] > 0

    train_res = task_train_tabular_models()
    assert len(train_res["completed_models"]) == 5
    assert (data_root / "processed" / "ml" / "latest_eval_metrics.json").exists()

    gate_res = task_evaluate_quality_gates()
    assert gate_res["all_blocking_passed"] is True

    # DAG 3: Independent LLM SFT + DPO fine-tune & safety gates
    ds_res = task_build_llm_datasets()
    assert ds_res["sft_train_rows"] > 0
    assert ds_res["dpo_rows"] > 0

    sft_res = task_run_sft_finetune()
    assert sft_res["status"] == "completed"
    assert (model_root / "qwen2.5-7b-cart-sft" / "adapter_config_manifest.json").exists()

    dpo_res = task_run_dpo_alignment()
    assert dpo_res["status"] == "completed"
    assert (model_root / "qwen2.5-7b-cart-dpo" / "dpo_adapter_manifest.json").exists()

    llm_gates = task_evaluate_llm_gates()
    assert llm_gates["all_passed"] is True

    # Verify offline MLflow fallback recorded runs across data, ML, and LLM experiments
    saved_runs = list((mlruns_root / "runs").glob("*.json"))
    assert len(saved_runs) >= 8
