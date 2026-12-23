"""Unit & integration tests for W&B dual-tracking and gate-safe HuggingFace Hub publishing."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.utils.hf_hub import (
    publish_version_models_to_hf,
    pull_preprocessed_dataset_from_hf,
    push_preprocessed_dataset_to_hf,
)
from src.utils.wandb_tracker import WandbRunContext


class _FakeHfApi:
    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.created_repos: list[dict[str, Any]] = []
        self.uploaded_folders: list[dict[str, Any]] = []
        self.uploaded_files: list[dict[str, Any]] = []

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

    def upload_folder(self, **kwargs: Any) -> Any:
        self.uploaded_folders.append(kwargs)

        class _CommitInfo:
            oid = "abc123def456"

        return _CommitInfo()

    def upload_file(self, **kwargs: Any) -> Any:
        self.uploaded_files.append(kwargs)

        class _CommitInfo:
            oid = "file987654"

        return _CommitInfo()


class _FakeWandbRun:
    def __init__(self, run_id: str = "wb-run-001", url: str = "https://wandb.ai/team/proj/runs/wb-run-001") -> None:
        self.id = run_id
        self.url = url
        self.logged: list[dict[str, Any]] = []
        self.finished = False

    def log(self, metrics: dict[str, Any]) -> None:
        self.logged.append(metrics)

    def finish(self) -> None:
        self.finished = True


def _install_fake_wandb(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], list[_FakeWandbRun]]:
    init_calls: list[dict[str, Any]] = []
    runs: list[_FakeWandbRun] = []

    fake_wandb = types.ModuleType("wandb")

    def fake_init(**kwargs: Any) -> _FakeWandbRun:
        init_calls.append(kwargs)
        run = _FakeWandbRun(run_id=f"wb-run-{len(runs) + 1:03d}")
        runs.append(run)
        return run

    fake_wandb.init = fake_init  # type: ignore[attr-defined]

    integration_mod = types.ModuleType("wandb.integration")
    lgb_mod = types.ModuleType("wandb.integration.lightgbm")
    xgb_mod = types.ModuleType("wandb.integration.xgboost")

    lgb_marker = {"kind": "lgb_wb_callback"}
    xgb_marker = {"kind": "xgb_wb_callback"}

    lgb_mod.wandb_callback = lambda: lgb_marker  # type: ignore[attr-defined]

    class _FakeXgbCb:
        def __init__(self, log_model: bool = False) -> None:
            self.log_model = log_model
            self.marker = xgb_marker

    xgb_mod.WandbCallback = _FakeXgbCb  # type: ignore[attr-defined]

    integration_mod.lightgbm = lgb_mod  # type: ignore[attr-defined]
    integration_mod.xgboost = xgb_mod  # type: ignore[attr-defined]
    fake_wandb.integration = integration_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setitem(sys.modules, "wandb.integration", integration_mod)
    monkeypatch.setitem(sys.modules, "wandb.integration.lightgbm", lgb_mod)
    monkeypatch.setitem(sys.modules, "wandb.integration.xgboost", xgb_mod)

    return init_calls, runs


def test_wandb_and_hf_graceful_noop_without_credentials_or_in_smoke_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_MODEL_REPO_ID", raising=False)

    with WandbRunContext(run_name="test-run", job_type="tabular_ml", config={"lr": 0.05}) as wb:
        assert wb.active is False
        assert wb.run_id is None
        assert wb.run_url is None
        wb.log_metrics({"auc_roc": 0.85})
        assert wb.get_lightgbm_callbacks() == []
        assert wb.get_xgboost_callbacks() == []

    res_no_creds = publish_version_models_to_hf(tmp_path, "Abadon_data_preprocess_v1")
    assert res_no_creds["status"] == "skipped"

    fake_api = _FakeHfApi()
    res_smoke = publish_version_models_to_hf(
        tmp_path,
        "Abadon_data_preprocess_v1",
        execution_mode="smoke",
        repo_id="user/models",
        token="hf_fake",
        api_client=fake_api,
    )
    assert res_smoke["status"] == "skipped_smoke_mode"
    assert fake_api.uploaded_folders == []


def test_hf_publish_uploads_only_gate_passing_models(tmp_path: Path) -> None:
    ver_dir = tmp_path / "Abadon_data_preprocess_v1"
    for m_name in ("intent_classifier", "churn_predictor", "uplift_model"):
        m_dir = ver_dir / m_name
        m_dir.mkdir(parents=True)
        (m_dir / "model.bin").write_text("weights", encoding="utf-8")
    # checkpoints dir must always be skipped
    ckpt_dir = ver_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "pipeline_status.json").write_text("{}", encoding="utf-8")

    # churn_predictor fails its 0.70 gate; intent_classifier & uplift_model pass
    evaluated = {
        "intent_classifier": {"auc_roc": 0.85},
        "churn_predictor": {"auc_roc": 0.61},
        "uplift_model": {"qini_coefficient": 0.04},
    }
    fake_api = _FakeHfApi()
    res = publish_version_models_to_hf(
        model_version_dir=ver_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        evaluated_models=evaluated,
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api,
    )
    assert res["status"] == "uploaded"
    assert fake_api.created_repos[0] == {
        "repo_id": "tuanm/cart-abandon-models",
        "repo_type": "model",
        "private": True,
        "exist_ok": True,
    }
    uploaded_subpaths = {u["path_in_repo"] for u in fake_api.uploaded_folders}
    assert "Abadon_data_preprocess_v1/intent_classifier" in uploaded_subpaths
    assert "Abadon_data_preprocess_v1/uplift_model" in uploaded_subpaths
    assert "Abadon_data_preprocess_v1/churn_predictor" not in uploaded_subpaths
    assert "Abadon_data_preprocess_v1/checkpoints" not in uploaded_subpaths
    assert res["uploaded_models"] == ["intent_classifier", "uplift_model"]
    assert res["skipped_failed_gate_models"] == ["churn_predictor"]
    assert (ver_dir / "model_card_summary.md").exists()
    assert len(fake_api.uploaded_files) == 1
    assert fake_api.uploaded_files[0]["path_in_repo"] == "Abadon_data_preprocess_v1/model_card_summary.md"


def test_hf_publish_uploads_failed_candidates_only_when_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_UPLOAD_FAILED_CANDIDATES", "true")
    ver_dir = tmp_path / "Abadon_data_preprocess_v1"
    m_dir = ver_dir / "churn_predictor"
    m_dir.mkdir(parents=True)
    (m_dir / "model.bin").write_text("weights", encoding="utf-8")

    fake_api = _FakeHfApi()
    res = publish_version_models_to_hf(
        model_version_dir=ver_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        evaluated_models={"churn_predictor": {"auc_roc": 0.55}},
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api,
    )
    assert res["status"] == "no_passing_models"
    assert res["uploaded_models"] == []
    assert res["skipped_failed_gate_models"] == ["churn_predictor"]
    uploaded_subpaths = {u["path_in_repo"] for u in fake_api.uploaded_folders}
    assert "Abadon_data_preprocess_v1/_failed_gate/churn_predictor" in uploaded_subpaths


def test_hf_publish_refuses_smoke_mode_llm_stub_manifests(tmp_path: Path) -> None:
    ver_dir = tmp_path / "Abadon_data_preprocess_v1"
    sft_dir = ver_dir / "qwen_sft_adapter"
    sft_dir.mkdir(parents=True)
    (sft_dir / "adapter_config_manifest.json").write_text(
        json.dumps({"stage": "sft", "mode": "smoke"}), encoding="utf-8"
    )

    fake_api = _FakeHfApi()
    res = publish_version_models_to_hf(
        model_version_dir=ver_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api,
    )
    assert res["status"] == "skipped_smoke_mode"
    assert fake_api.uploaded_folders == []


def test_hf_publish_uses_monkeypatched_hf_api_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.utils.hf_hub as hf_hub_mod

    ver_dir = tmp_path / "Abadon_data_preprocess_v1"
    m_dir = ver_dir / "intent_classifier"
    m_dir.mkdir(parents=True)
    (m_dir / "model.bin").write_text("weights", encoding="utf-8")

    created_instances: list[_FakeHfApi] = []

    def _factory(token: str | None = None) -> _FakeHfApi:
        inst = _FakeHfApi(token=token)
        created_instances.append(inst)
        return inst

    monkeypatch.setattr(hf_hub_mod, "HfApi", _factory)
    res = publish_version_models_to_hf(
        model_version_dir=ver_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        evaluated_models={"intent_classifier": {"auc_roc": 0.90}},
        repo_id="tuanm/cart-abandon-models",
        token="hf_live_token",
    )
    assert res["status"] == "uploaded"
    assert len(created_instances) == 1
    assert created_instances[0].token == "hf_live_token"


def test_hf_dataset_push_and_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preprocess_dir = tmp_path / "Abadon_data_preprocess_v1"
    preprocess_dir.mkdir(parents=True)
    (preprocess_dir / "manifest.json").write_text('{"ok": true}', encoding="utf-8")

    # Missing creds -> graceful skip for both push and pull
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_DATASET_REPO_ID", raising=False)
    assert push_preprocessed_dataset_to_hf(preprocess_dir, "Abadon_data_preprocess_v1")["status"] == "skipped"
    assert pull_preprocessed_dataset_from_hf(tmp_path / "dl", "Abadon_data_preprocess_v1")["status"] == "skipped"

    fake_api = _FakeHfApi()
    push_res = push_preprocessed_dataset_to_hf(
        preprocess_dir=preprocess_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        repo_id="tuanm/cart-abandon-data",
        token="hf_ds_token",
        api_client=fake_api,
    )
    assert push_res["status"] == "uploaded"
    assert fake_api.created_repos[0] == {
        "repo_id": "tuanm/cart-abandon-data",
        "repo_type": "dataset",
        "private": True,
        "exist_ok": True,
    }
    assert fake_api.uploaded_folders[0]["path_in_repo"] == "Abadon_data_preprocess_v1"
    assert fake_api.uploaded_folders[0]["repo_type"] == "dataset"
    assert push_res["commit_oid"] == "abc123def456"

    # Test pull with an api_client providing snapshot_download
    dl_calls: list[dict[str, Any]] = []

    class _FakePullApi(_FakeHfApi):
        def snapshot_download(self, **kwargs: Any) -> str:
            dl_calls.append(kwargs)
            return str(tmp_path / "dl" / "Abadon_data_preprocess_v1")

    pull_res = pull_preprocessed_dataset_from_hf(
        data_root=tmp_path / "dl",
        preprocess_version="Abadon_data_preprocess_v1",
        repo_id="tuanm/cart-abandon-data",
        token="hf_ds_token",
        api_client=_FakePullApi(),
    )
    assert pull_res["status"] == "downloaded"
    assert len(dl_calls) == 1
    assert dl_calls[0]["repo_id"] == "tuanm/cart-abandon-data"
    assert dl_calls[0]["repo_type"] == "dataset"
    assert "Abadon_data_preprocess_v1/**" in dl_calls[0]["allow_patterns"]


def test_wandb_run_context_active_and_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls, runs = _install_fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_API_KEY", "wb_fake_key")
    monkeypatch.setenv("WANDB_PROJECT", "my-cart-proj")
    monkeypatch.setenv("WANDB_ENTITY", "my-team")

    with WandbRunContext(
        run_name="intent-v1",
        job_type="tabular_ml",
        config={"lr": 0.05},
        tags=["sprint-02"],
        group="Abadon_data_preprocess_v1",
    ) as wb:
        assert wb.active is True
        assert wb.run_id == "wb-run-001"
        assert wb.run_url == "https://wandb.ai/team/proj/runs/wb-run-001"
        wb.log_metrics({"auc_roc": 0.87, "bad": "ignored", "flag": True, "nan": float("nan")})
        lgb_cbs = wb.get_lightgbm_callbacks()
        xgb_cbs = wb.get_xgboost_callbacks()
        assert len(lgb_cbs) == 1
        assert len(xgb_cbs) == 1
        assert xgb_cbs[0].log_model is False

    assert len(init_calls) == 1
    assert init_calls[0]["project"] == "my-cart-proj"
    assert init_calls[0]["entity"] == "my-team"
    assert init_calls[0]["name"] == "intent-v1"
    assert init_calls[0]["job_type"] == "tabular_ml"
    assert init_calls[0]["group"] == "Abadon_data_preprocess_v1"
    assert init_calls[0]["tags"] == ["sprint-02"]
    assert init_calls[0]["reinit"] is True
    assert runs[0].logged == [{"auc_roc": 0.87}]
    assert runs[0].finished is True


def test_pipeline_runner_wires_wandb_callbacks_and_mlflow_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.training.pipeline_runner import TrainingConfig, run_training_pipeline
    from src.utils.storage import write_tabular_records

    _install_fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_API_KEY", "wb_fake_key")
    mlruns_dir = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")

    ml_dir = tmp_path / "processed" / "ml"
    model_dir = tmp_path / "models"
    ckpt_dir = model_dir / "checkpoints"
    for m in ("intent_classifier", "churn_predictor"):
        prefix = m.split("_")[0]
        write_tabular_records([{"x": 1}], ml_dir / f"{prefix}_train.parquet")
        write_tabular_records([{"x": 1}], ml_dir / f"{prefix}_eval.parquet")

    received_callbacks: dict[str, list[Any]] = {}

    def _fake_import(model_name: str) -> type:
        class _CbTrainer:
            def __init__(self, schema_path: str = "configs/feature_schema.yaml") -> None:
                self.registry = type("R", (), {"schema_version": "1.1.0"})()

            def fit(
                self,
                train_records: Any,
                eval_records: Any,
                extra_callbacks: list[Any] | None = None,
            ) -> dict[str, float]:
                received_callbacks[model_name] = list(extra_callbacks or [])
                return {"auc_roc": 0.88}

            def save_artifact(self, out: Path) -> Path:
                out.mkdir(parents=True, exist_ok=True)
                p = out / f"{model_name}.bin"
                p.write_text("ok", encoding="utf-8")
                return p

        return _CbTrainer

    monkeypatch.setattr("src.training.pipeline_runner._import_trainer", _fake_import)

    cfg = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=model_dir,
        checkpoint_dir=ckpt_dir,
        models_to_train=["intent_classifier", "churn_predictor"],
        preprocess_version="Abadon_data_preprocess_v1",
        enable_mlflow=True,
        enable_wandb=True,
    )
    run_training_pipeline(cfg)

    assert len(received_callbacks["intent_classifier"]) == 1
    assert received_callbacks["intent_classifier"][0] == {"kind": "lgb_wb_callback"}
    assert len(received_callbacks["churn_predictor"]) == 1
    assert received_callbacks["churn_predictor"][0].marker == {"kind": "xgb_wb_callback"}

    # latest_eval_metrics.json must stay strictly numeric dicts
    metrics_payload = json.loads((ml_dir / "latest_eval_metrics.json").read_text(encoding="utf-8"))
    for _m_name, m_dict in metrics_payload.items():
        for v in m_dict.values():
            assert isinstance(v, (int, float)) and not isinstance(v, bool)

    # MLflow tags must cross-link wandb_run_id and wandb_run_url
    intent_runs = [json.loads(p.read_text(encoding="utf-8")) for p in (mlruns_dir / "runs").glob("intent_classifier_*.json")]
    assert len(intent_runs) == 1
    assert intent_runs[0]["tags"]["wandb_run_id"].startswith("wb-run-")
    assert intent_runs[0]["tags"]["wandb_run_url"].startswith("https://wandb.ai/")

    # pipeline_status.json must carry wandb metadata
    status_payload = json.loads((ckpt_dir / "pipeline_status.json").read_text(encoding="utf-8"))
    assert status_payload["stages"]["train_intent_classifier"]["wandb_run_id"].startswith("wb-run-")
    assert status_payload["stages"]["train_intent_classifier"]["wandb_run_url"].startswith("https://wandb.ai/")


def test_llm_runner_disables_wandb_in_smoke_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.download_datasets import generate_synthetic_demo_data
    from src.data_prep.catalog_loader import export_catalog_jsonl
    from src.llm_finetune import build_sft_and_dpo_datasets
    from src.llm_finetune.runner import run_dpo_stage, run_sft_stage

    init_calls, _runs = _install_fake_wandb(monkeypatch)
    monkeypatch.setenv("WANDB_API_KEY", "wb_fake_key")
    mlruns_dir = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")

    raw_dir = tmp_path / "raw"
    llm_dir = tmp_path / "processed" / "llm"
    model_root = tmp_path / "models"
    generate_synthetic_demo_data(raw_dir, seed=3, n_users=12)
    catalog_jsonl = llm_dir / "vietnamese_catalog.jsonl"
    export_catalog_jsonl(raw_dir / "tiki_shopee_catalog", catalog_jsonl)
    build_sft_and_dpo_datasets(catalog_jsonl=catalog_jsonl, output_dir=llm_dir, max_combinations=24, seed=42)

    run_sft_stage(mode="smoke", enable_mlflow=True, llm_data_dir=llm_dir, model_root=model_root)
    run_dpo_stage(mode="smoke", enable_mlflow=True, llm_data_dir=llm_dir, model_root=model_root)
    assert init_calls == []


def test_hf_publish_fail_closed_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("HF_UPLOAD_FAILED_CANDIDATES", raising=False)

    # 1. File instead of directory must skip cleanly (is_dir guard)
    not_a_dir = tmp_path / "not_a_dir.txt"
    not_a_dir.write_text("oops", encoding="utf-8")
    fake_api = _FakeHfApi()
    res_file = publish_version_models_to_hf(
        model_version_dir=not_a_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api,
    )
    assert res_file["status"] == "skipped"
    assert fake_api.created_repos == []

    # 2. Stale gated model absent from evaluated_models must NOT upload (fail-closed)
    ver_dir = tmp_path / "Abadon_data_preprocess_v1"
    for m_name in ("intent_classifier", "churn_predictor"):
        m_dir = ver_dir / m_name
        m_dir.mkdir(parents=True)
        (m_dir / "model.bin").write_text("weights", encoding="utf-8")

    res_uneval = publish_version_models_to_hf(
        model_version_dir=ver_dir,
        preprocess_version="Abadon_data_preprocess_v1",
        evaluated_models={"intent_classifier": {"auc_roc": 0.86}},
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api,
    )
    assert res_uneval["status"] == "uploaded"
    assert res_uneval["uploaded_models"] == ["intent_classifier"]
    assert res_uneval["skipped_failed_gate_models"] == []
    assert res_uneval["skipped_unevaluated_models"] == ["churn_predictor"]
    uploaded_subpaths = {u["path_in_repo"] for u in fake_api.uploaded_folders}
    assert "Abadon_data_preprocess_v1/churn_predictor" not in uploaded_subpaths

    # 3. Corrupt LLM manifest must warn and fail closed (skip upload)
    corrupt_ver_dir = tmp_path / "Abadon_data_preprocess_v2"
    sft_dir = corrupt_ver_dir / "qwen_sft_adapter"
    sft_dir.mkdir(parents=True)
    (sft_dir / "adapter_config_manifest.json").write_text("{bad json", encoding="utf-8")
    fake_api_corrupt = _FakeHfApi()
    with caplog.at_level("WARNING"):
        res_corrupt = publish_version_models_to_hf(
            model_version_dir=corrupt_ver_dir,
            preprocess_version="Abadon_data_preprocess_v2",
            repo_id="tuanm/cart-abandon-models",
            token="hf_test_token",
            api_client=fake_api_corrupt,
        )
    assert res_corrupt["status"] == "skipped_smoke_mode"
    assert res_corrupt["skipped_smoke_models"] == ["qwen_sft_adapter"]
    assert fake_api_corrupt.created_repos == []
    assert fake_api_corrupt.uploaded_folders == []
    assert any("could not be parsed as JSON" in r.message for r in caplog.records)

    # 4. Zero passing models (and failed upload disabled) must skip create_repo & remote card upload
    fail_only_dir = tmp_path / "Abadon_data_preprocess_v3"
    c_dir = fail_only_dir / "churn_predictor"
    c_dir.mkdir(parents=True)
    (c_dir / "model.bin").write_text("weights", encoding="utf-8")
    fake_api_noop = _FakeHfApi()
    res_none = publish_version_models_to_hf(
        model_version_dir=fail_only_dir,
        preprocess_version="Abadon_data_preprocess_v3",
        evaluated_models={"churn_predictor": {"auc_roc": 0.50}},
        repo_id="tuanm/cart-abandon-models",
        token="hf_test_token",
        api_client=fake_api_noop,
    )
    assert res_none["status"] == "no_passing_models"
    assert res_none["uploaded_models"] == []
    assert res_none["skipped_failed_gate_models"] == ["churn_predictor"]
    assert fake_api_noop.created_repos == []
    assert fake_api_noop.uploaded_folders == []
    assert fake_api_noop.uploaded_files == []
    assert not (fail_only_dir / "model_card_summary.md").exists()


def test_wandb_logs_warning_on_init_failure_without_raising(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("WANDB_MODE", "offline")
    fake_wandb = types.ModuleType("wandb")

    def _boom(**kwargs: Any) -> None:
        raise RuntimeError("simulated wandb init failure")

    fake_wandb.init = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    with caplog.at_level("WARNING", logger="src.utils.wandb_tracker"):
        with WandbRunContext(run_name="warn-test", job_type="tabular_ml") as wb:
            assert wb.active is False
            assert wb.run_id is None

    assert any("simulated wandb init failure" in r.message for r in caplog.records)

