"""Tests for Airflow DAG task callables, Quality Gate enforcement, and DVC/Docker configs."""

from __future__ import annotations

from pathlib import Path
import json
import shutil

import pytest

from dags.cart_abandonment_data_dag import (
    task_check_auto_trigger,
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
        "uplift_model": {"auuc": 0.045, "qini_coefficient": 0.035},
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
                "qini_coefficient": 0.05,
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
    assert (
        data_root / "processed" / "Abadon_data_preprocess_v0" / "ml" / "latest_eval_metrics.json"
    ).exists()

    gate_res = task_evaluate_quality_gates()
    assert gate_res["all_blocking_passed"] is True

    # DAG 3: Independent LLM SFT + DPO fine-tune & safety gates
    ds_res = task_build_llm_datasets()
    assert ds_res["sft_train_rows"] > 0
    assert ds_res["dpo_rows"] > 0

    sft_res = task_run_sft_finetune()
    assert sft_res["status"] == "completed"
    assert (
        model_root
        / "Abadon_data_preprocess_v0"
        / "qwen2.5-7b-cart-sft"
        / "adapter_config_manifest.json"
    ).exists()

    dpo_res = task_run_dpo_alignment()
    assert dpo_res["status"] == "completed"
    assert (
        model_root
        / "Abadon_data_preprocess_v0"
        / "qwen2.5-7b-cart-dpo"
        / "dpo_adapter_manifest.json"
    ).exists()

    llm_gates = task_evaluate_llm_gates()
    assert llm_gates["all_passed"] is True

    # Verify offline MLflow fallback recorded runs across data, ML, and LLM experiments
    saved_runs = list((mlruns_root / "runs").glob("*.json"))
    assert len(saved_runs) >= 8


def test_multi_version_progression_manual_cleanup_and_ui_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.download_datasets import generate_synthetic_demo_data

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
    monkeypatch.chdir(repo_root)

    monkeypatch.setattr(
        "src.training.pipeline_runner._import_trainer",
        _make_stub_trainer,
    )

    # 1. Run v0 (synthetic demo bootstrap -> Abadon_data_raw_v0 -> Abadon_data_preprocess_v0)
    ingest_v0 = task_ensure_raw_data()
    assert ingest_v0["raw_version"] == "Abadon_data_raw_v0"
    assert ingest_v0["preprocess_version"] == "Abadon_data_preprocess_v0"
    assert task_validate_raw_data()["overall_passed"] is True
    task_run_feature_engineering()
    task_log_dataset_lineage_mlflow()

    # 2. Externally prepare Abadon_data_raw_v1 and run DAG 1 tasks
    generate_synthetic_demo_data(data_root / "raw" / "Abadon_data_raw_v1", seed=99, n_users=120)
    ingest_v1 = task_ensure_raw_data()
    assert ingest_v1["raw_version"] == "Abadon_data_raw_v1"
    assert ingest_v1["preprocess_version"] == "Abadon_data_preprocess_v1"
    assert task_validate_raw_data()["overall_passed"] is True
    task_run_feature_engineering()
    task_log_dataset_lineage_mlflow()

    manifest_v1 = json.loads(
        (data_root / "processed" / "Abadon_data_preprocess_v1" / "lineage_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest_v1["raw_version"] == "Abadon_data_raw_v1"
    assert manifest_v1["preprocess_version"] == "Abadon_data_preprocess_v1"
    assert manifest_v1["data_mlflow_run_id"]

    # 3. Train explicitly on older v0 via dag_run.conf, then train on 'latest' (v1)
    v0_conf = type("DR", (), {"conf": {"preprocess_version": "Abadon_data_preprocess_v0", "force_retrain": True}})()
    counts_v0 = task_verify_processed_features(dag_run=v0_conf)
    assert counts_v0["preprocess_version"] == "Abadon_data_preprocess_v0"
    train_v0 = task_train_tabular_models(dag_run=v0_conf)
    assert Path(train_v0["model_root"]) == model_root / "Abadon_data_preprocess_v0"
    assert (model_root / "Abadon_data_preprocess_v0" / "intent_classifier" / "model.stub.json").exists()
    assert task_evaluate_quality_gates(dag_run=v0_conf)["all_blocking_passed"] is True

    counts_v1 = task_verify_processed_features()
    assert counts_v1["preprocess_version"] == "Abadon_data_preprocess_v1"
    train_v1 = task_train_tabular_models()
    assert Path(train_v1["model_root"]) == model_root / "Abadon_data_preprocess_v1"
    assert (model_root / "Abadon_data_preprocess_v1" / "intent_classifier" / "model.stub.json").exists()
    assert task_evaluate_quality_gates()["all_blocking_passed"] is True

    intent_runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (mlruns_root / "runs").glob("intent_classifier_*.json")
        if p.read_text(encoding="utf-8")
    ]
    train_runs = [r for r in intent_runs if r.get("tags", {}).get("pipeline") == "tabular_ml"]
    assert {r["params"]["preprocess_version"] for r in train_runs} == {
        "Abadon_data_preprocess_v0",
        "Abadon_data_preprocess_v1",
    }
    assert {r["params"]["raw_version"] for r in train_runs} == {
        "Abadon_data_raw_v0",
        "Abadon_data_raw_v1",
    }
    assert all(r["tags"].get("data_lineage_run_id") for r in train_runs)

    # 4. Manual deletion of v0 must keep 'latest' working on v1 and fail clearly for v0
    shutil.rmtree(data_root / "raw" / "Abadon_data_raw_v0")
    shutil.rmtree(data_root / "processed" / "Abadon_data_preprocess_v0")

    latest_after_delete = task_verify_processed_features()
    assert latest_after_delete["preprocess_version"] == "Abadon_data_preprocess_v1"

    with pytest.raises(FileNotFoundError, match="Abadon_data_preprocess_v1"):
        task_verify_processed_features(dag_run=v0_conf)

    # 5. Auto-trigger toggle matrix (global env/Variable fallback + per-run Param override)
    monkeypatch.setenv("AUTO_TRIGGER_TRAINING", "true")
    assert task_check_auto_trigger() is True
    assert task_check_auto_trigger(params={"auto_trigger_training": "false"}) is False

    monkeypatch.setenv("AUTO_TRIGGER_TRAINING", "false")
    assert task_check_auto_trigger() is False
    assert task_check_auto_trigger(params={"auto_trigger_training": "true"}) is True
