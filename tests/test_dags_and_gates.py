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
    task_publish_llm_to_hf,
    task_run_dpo_alignment,
    task_run_sft_finetune,
)
from dags.cart_abandonment_training_dag import (
    task_evaluate_quality_gates,
    task_publish_models_to_hf,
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


class _FakeHfApi:
    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.created_repos: list[dict] = []
        self.uploaded_folders: list[dict] = []
        self.uploaded_files: list[dict] = []

    def create_repo(
        self,
        repo_id: str,
        repo_type: str = "model",
        private: bool = True,
        exist_ok: bool = True,
    ) -> str:
        self.created_repos.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "private": private,
                "exist_ok": exist_ok,
            }
        )
        return f"https://huggingface.co/{repo_id}"

    def upload_folder(self, **kwargs) -> object:
        self.uploaded_folders.append(kwargs)
        return type("_CommitInfo", (), {"oid": "abc123def456"})()

    def upload_file(self, **kwargs) -> object:
        self.uploaded_files.append(kwargs)
        return type("_CommitInfo", (), {"oid": "file987654"})()


def test_training_dag_publishes_passing_models_even_when_one_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.utils.hf_hub as hf_hub_mod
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
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_MODEL_REPO_ID", "user/models")
    monkeypatch.delenv("HF_UPLOAD_FAILED_CANDIDATES", raising=False)
    monkeypatch.chdir(repo_root)

    # 1. Generate demo data into Abadon_data_raw_v0 & run data DAG with duckdb engine
    generate_synthetic_demo_data(data_root / "raw" / "Abadon_data_raw_v0", seed=7, n_users=80)
    ingest_res = task_ensure_raw_data()
    assert ingest_res["raw_version"] == "Abadon_data_raw_v0"
    assert task_validate_raw_data()["overall_passed"] is True
    feat_res = task_run_feature_engineering(params={"rees46_engine": "duckdb"})
    assert feat_res["rees46_engine"] == "duckdb"
    task_log_dataset_lineage_mlflow()

    manifest_path = data_root / "processed" / "Abadon_data_preprocess_v0" / "lineage_manifest.json"
    manifest_before = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_before["rees46_engine"] == "duckdb"

    # 2. Verify features & train tabular models with stub trainer
    monkeypatch.setattr(
        "src.training.pipeline_runner._import_trainer",
        _make_stub_trainer,
    )
    counts = task_verify_processed_features()
    assert counts["intent_train.parquet"] > 0

    train_res = task_train_tabular_models()
    assert len(train_res["completed_models"]) == 5

    # Force churn_predictor below its 0.70 blocking gate while the other 4 pass
    metrics_path = (
        data_root / "processed" / "Abadon_data_preprocess_v0" / "ml" / "latest_eval_metrics.json"
    )
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_payload["churn_predictor"]["auc_roc"] = 0.55
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # 3. Quality gates MUST still raise RuntimeError
    with pytest.raises(RuntimeError, match="churn_predictor"):
        task_evaluate_quality_gates()

    # 4. HF publish MUST still upload the 4 passing models, skip churn_predictor, and log manifest
    created_apis: list[_FakeHfApi] = []

    def _api_factory(token: str | None = None) -> _FakeHfApi:
        api = _FakeHfApi(token=token)
        created_apis.append(api)
        return api

    monkeypatch.setattr(hf_hub_mod, "HfApi", _api_factory)

    publish_res = task_publish_models_to_hf()
    assert publish_res["status"] == "uploaded"
    assert sorted(publish_res["uploaded_models"]) == [
        "channel_selector",
        "intent_classifier",
        "timing_optimizer",
        "uplift_model",
    ]
    assert publish_res["skipped_failed_gate_models"] == ["churn_predictor"]
    assert len(created_apis) == 1
    assert created_apis[0].token == "hf_test"
    uploaded_subpaths = {u["path_in_repo"] for u in created_apis[0].uploaded_folders}
    assert uploaded_subpaths == {
        "Abadon_data_preprocess_v0/intent_classifier",
        "Abadon_data_preprocess_v0/uplift_model",
        "Abadon_data_preprocess_v0/timing_optimizer",
        "Abadon_data_preprocess_v0/channel_selector",
    }
    assert "Abadon_data_preprocess_v0/churn_predictor" not in uploaded_subpaths

    manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "hf_models_publish" in manifest_after
    assert manifest_after["hf_models_publish"]["status"] == "uploaded"
    assert manifest_after["hf_models_publish"]["skipped_failed_gate_models"] == ["churn_predictor"]
    assert sorted(manifest_after["hf_models_publish"]["uploaded_models"]) == [
        "channel_selector",
        "intent_classifier",
        "timing_optimizer",
        "uplift_model",
    ]


def test_llm_dag_publish_skips_in_smoke_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.utils.hf_hub as hf_hub_mod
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
    monkeypatch.setenv("LLM_EXECUTION_MODE", "smoke")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_MODEL_REPO_ID", "user/models")
    monkeypatch.chdir(repo_root)

    generate_synthetic_demo_data(data_root / "raw" / "Abadon_data_raw_v0", seed=11, n_users=30)
    task_ensure_raw_data()
    task_run_feature_engineering()
    task_log_dataset_lineage_mlflow()

    created_apis: list[_FakeHfApi] = []
    monkeypatch.setattr(hf_hub_mod, "HfApi", lambda token=None: created_apis.append(_FakeHfApi(token)) or created_apis[-1])

    res = task_publish_llm_to_hf()
    assert res["status"] == "skipped_smoke_mode"
    assert created_apis == []


def test_verify_processed_features_uses_count_tabular_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.utils.storage as storage_mod
    from scripts.download_datasets import generate_synthetic_demo_data

    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    mlruns_root = tmp_path / "mlruns"

    monkeypatch.setenv("REPO_ROOT", str(repo_root))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_root))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")
    monkeypatch.chdir(repo_root)

    generate_synthetic_demo_data(data_root / "raw" / "Abadon_data_raw_v0", seed=5, n_users=40)
    task_ensure_raw_data()
    task_run_feature_engineering()
    task_log_dataset_lineage_mlflow()

    def _forbidden_read(*args, **kwargs):
        raise AssertionError("task_verify_processed_features must use count_tabular_records, not read_tabular_records")

    monkeypatch.setattr(storage_mod, "read_tabular_records", _forbidden_read)

    counts = task_verify_processed_features()
    assert counts["intent_train.parquet"] > 0
    assert counts["intent_eval.parquet"] > 0
    assert counts["churn_train.parquet"] > 0
    assert counts["uplift_train.parquet"] > 0
    assert counts["channel_train.parquet"] > 0
    assert counts["timing_train.parquet"] > 0


def test_data_dag_auto_download_kaggle_and_hf_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.download_datasets as dl_mod
    import src.utils.hf_hub as hf_hub_mod

    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    mlruns_root = tmp_path / "mlruns"

    monkeypatch.setenv("REPO_ROOT", str(repo_root))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_root))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")
    monkeypatch.setenv("USE_SYNTHETIC_DEMO", "false")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_DATASET_REPO_ID", "user/datasets")
    monkeypatch.chdir(repo_root)

    dl_calls: list[tuple[Path, str]] = []

    def _fake_download(dr: Path | str, raw_version: str = "v1", include_criteo: bool = False) -> Path:
        dl_calls.append((Path(dr), raw_version))
        target = Path(dr) / "raw" / f"Abadon_data_raw_{raw_version}"
        dl_mod.generate_synthetic_demo_data(target, seed=13, n_users=30)
        return target

    monkeypatch.setattr(dl_mod, "download_versioned_kaggle_datasets", _fake_download)

    ingest_res = task_ensure_raw_data(params={"auto_download_kaggle": True})
    assert dl_calls == [(data_root, "v1")]
    assert ingest_res["raw_version"] == "Abadon_data_raw_v1"
    assert ingest_res["preprocess_version"] == "Abadon_data_preprocess_v1"
    assert ingest_res["status"] == "kaggle_downloaded"

    assert task_validate_raw_data()["overall_passed"] is True
    task_run_feature_engineering(params={"rees46_engine": "duckdb"})

    created_apis: list[_FakeHfApi] = []
    monkeypatch.setattr(
        hf_hub_mod,
        "HfApi",
        lambda token=None: created_apis.append(_FakeHfApi(token)) or created_apis[-1],
    )
    lineage_res = task_log_dataset_lineage_mlflow(params={"push_preprocessed_to_hf": True})
    assert int(lineage_res["experiments_count"]) == 7
    assert len(created_apis) == 1
    assert created_apis[0].uploaded_folders[0]["repo_type"] == "dataset"
    assert created_apis[0].uploaded_folders[0]["path_in_repo"] == "Abadon_data_preprocess_v1"

    manifest = json.loads(
        (data_root / "processed" / "Abadon_data_preprocess_v1" / "lineage_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["hf_dataset_publish"]["status"] == "uploaded"


def test_training_dag_pull_from_hf_and_publish_skips_without_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.utils.hf_hub as hf_hub_mod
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
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_MODEL_REPO_ID", "user/models")
    monkeypatch.setenv("HF_DATASET_REPO_ID", "user/datasets")
    monkeypatch.chdir(repo_root)

    # First build a real v1 preprocess dir in a separate staging location
    stage_root = tmp_path / "stage_data"
    generate_synthetic_demo_data(stage_root / "raw" / "Abadon_data_raw_v1", seed=21, n_users=30)
    monkeypatch.setenv("DATA_ROOT", str(stage_root))
    task_ensure_raw_data()
    task_run_feature_engineering()
    task_log_dataset_lineage_mlflow()

    # Now switch DATA_ROOT to empty data_root and fake HF pull copying v1 into data_root/processed/
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    pull_calls: list[dict] = []

    def _fake_pull(data_root: Path | str, preprocess_version: str, **kwargs) -> dict:
        pull_calls.append({"data_root": Path(data_root), "preprocess_version": preprocess_version})
        shutil.copytree(
            stage_root / "processed" / preprocess_version,
            Path(data_root) / preprocess_version,
        )
        return {"status": "downloaded", "preprocess_version": preprocess_version}

    monkeypatch.setattr(hf_hub_mod, "pull_preprocessed_dataset_from_hf", _fake_pull)

    v1_params = {"preprocess_version": "Abadon_data_preprocess_v1", "pull_preprocessed_from_hf": True}
    counts = task_verify_processed_features(params=v1_params)
    assert pull_calls == [
        {"data_root": data_root / "processed", "preprocess_version": "Abadon_data_preprocess_v1"}
    ]
    assert counts["preprocess_version"] == "Abadon_data_preprocess_v1"
    assert counts["intent_train.parquet"] > 0

    # No models trained yet -> task_publish_models_to_hf must skip gracefully
    res_skip = task_publish_models_to_hf(params={"preprocess_version": "Abadon_data_preprocess_v1"})
    assert res_skip["status"] == "skipped"


def test_training_dag_review_fix_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.download_datasets as dl_mod
    import src.utils.hf_hub as hf_hub_mod

    repo_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "data"
    model_root = tmp_path / "models"
    monkeypatch.setenv("REPO_ROOT", str(repo_root))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("MODEL_ROOT", str(model_root))
    monkeypatch.setenv("USE_SYNTHETIC_DEMO", "false")
    monkeypatch.chdir(repo_root)

    # 1. Upstream verify_processed_features failed -> publish skips cleanly
    class _FakeFailedVerifyDR:
        conf: dict = {}

        def get_task_instance(self, task_id: str):
            if task_id == "verify_processed_features":
                return type("_TI", (), {"state": "failed"})()
            return None

    res_upstream = task_publish_models_to_hf(dag_run=_FakeFailedVerifyDR())
    assert res_upstream["status"] == "skipped"
    assert res_upstream["reason"] == "upstream_verify_failed"

    # 2. FileNotFoundError resolving context -> publish skips cleanly instead of crashing
    res_missing_ctx = task_publish_models_to_hf(
        params={"preprocess_version": "Abadon_data_preprocess_v9"}
    )
    assert res_missing_ctx["status"] == "skipped"
    assert "Abadon_data_preprocess_v9" in res_missing_ctx["reason"]

    # 3. Skipped HF publish must NOT overwrite existing manifest["hf_models_publish"]
    pre_dir = data_root / "processed" / "Abadon_data_preprocess_v1"
    (pre_dir / "ml").mkdir(parents=True)
    (pre_dir / "ml" / "latest_eval_metrics.json").write_text(
        json.dumps({"intent_classifier": {"auc_roc": 0.90}}), encoding="utf-8"
    )
    sentinel = {"status": "uploaded", "uploaded_models": ["intent_classifier"]}
    manifest_path = pre_dir / "lineage_manifest.json"
    manifest_path.write_text(
        json.dumps({"hf_models_publish": sentinel}), encoding="utf-8"
    )
    (model_root / "Abadon_data_preprocess_v1" / "intent_classifier").mkdir(parents=True)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_MODEL_REPO_ID", raising=False)
    res_no_creds = task_publish_models_to_hf(
        params={"preprocess_version": "Abadon_data_preprocess_v1"}
    )
    assert res_no_creds["status"] == "skipped"
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["hf_models_publish"] == sentinel

    # 4. HF pull skipped -> task_verify_processed_features raises FileNotFoundError with status & reason
    monkeypatch.setattr(
        hf_hub_mod,
        "pull_preprocessed_dataset_from_hf",
        lambda **kwargs: {
            "status": "skipped",
            "reason": "missing_hf_credentials_or_dataset_repo_id",
        },
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        task_verify_processed_features(
            params={
                "preprocess_version": "Abadon_data_preprocess_v2",
                "pull_preprocessed_from_hf": True,
            }
        )
    assert "skipped" in str(exc_info.value)
    assert "missing_hf_credentials_or_dataset_repo_id" in str(exc_info.value)

    # 5. Failing/empty Kaggle downloader must not be invoked twice
    calls: list[str] = []

    def _empty_download(dr, raw_version="v1", include_criteo=False):
        calls.append(raw_version)
        return Path(dr) / "raw" / f"Abadon_data_raw_{raw_version}"

    monkeypatch.setattr(dl_mod, "download_versioned_kaggle_datasets", _empty_download)
    with pytest.raises(FileNotFoundError):
        task_ensure_raw_data(params={"auto_download_kaggle": True})
    assert calls == ["v1"]
