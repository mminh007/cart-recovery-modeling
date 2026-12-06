"""Unit & integration tests for the 5 tabular ML trainers and checkpointed pipeline runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.download_datasets import generate_synthetic_demo_data
from src.data_prep.chunked_io import PipelineStatus
from src.data_prep.feature_engineering import run_feature_pipeline
from src.ml_models import (
    BaseTabularTrainer,
    ChannelSelectorTrainer,
    ChurnPredictorTrainer,
    IntentClassifierTrainer,
    TimingOptimizerTrainer,
    UpliftModelTrainer,
)
from src.training.pipeline_runner import (
    MODEL_REGISTRY,
    TrainingConfig,
    run_training_pipeline,
    train_single_model,
)


def test_all_five_trainers_initialize_from_feature_schema() -> None:
    intent = IntentClassifierTrainer("configs/feature_schema.yaml")
    assert intent.target_col == "purchased_within_7d"
    assert len(intent.feature_cols) == 21

    churn = ChurnPredictorTrainer("configs/feature_schema.yaml")
    assert churn.target_col == "churned_30d"
    assert len(churn.feature_cols) == 19

    uplift = UpliftModelTrainer("configs/feature_schema.yaml")
    assert uplift.target_col == "conversion"
    assert uplift.treatment_col == "treatment"
    assert len(uplift.feature_cols) == 11

    timing = TimingOptimizerTrainer("configs/feature_schema.yaml")
    assert timing.duration_col == "hours_until_return"
    assert timing.event_col == "event_returned"
    assert len(timing.feature_cols) == 6

    channel = ChannelSelectorTrainer("configs/feature_schema.yaml")
    assert channel.target_col == "optimal_channel"
    assert len(channel.feature_cols) == 9
    assert set(channel.CHANNEL_LABELS) == {"email", "push", "sms", "zalo"}

    # Schema validation must reject malformed rows on trainers
    with pytest.raises(ValueError, match="schema contract"):
        intent.validate_training_data([{"cart_total_value": -5.0}])


def test_save_artifact_before_fit_raises_runtime_error(tmp_path: Path) -> None:
    for cls in (
        IntentClassifierTrainer,
        ChurnPredictorTrainer,
        UpliftModelTrainer,
        TimingOptimizerTrainer,
        ChannelSelectorTrainer,
    ):
        trainer = cls("configs/feature_schema.yaml")
        with pytest.raises(RuntimeError, match="before fit"):
            trainer.save_artifact(tmp_path / trainer.model_name)


def test_uplift_auuc_and_qini_metrics_work_without_numpy2_breakage() -> None:
    # Ranked high-to-low uplift: top treated convert, control does not
    tau = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1, 0.05, 0.01]
    t = [1, 1, 0, 0, 1, 0, 1, 0]
    y = [1, 1, 0, 0, 0, 0, 0, 0]

    auuc = UpliftModelTrainer._compute_auuc(tau, y, t)
    qini = UpliftModelTrainer._compute_qini(tau, y, t)
    assert auuc > 0.0
    assert qini > 0.0


def test_pipeline_runner_trains_checkpoints_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    ml_dir = tmp_path / "processed" / "ml"
    llm_dir = tmp_path / "processed" / "llm"
    model_dir = tmp_path / "models"
    cp_dir = tmp_path / "checkpoints"

    generate_synthetic_demo_data(raw_dir, seed=21, n_users=50)
    run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=ml_dir,
        llm_output_dir=llm_dir,
        schema_path="configs/feature_schema.yaml",
    )

    passing_metrics: dict[str, dict[str, float]] = {
        "intent_classifier": {"auc_roc": 0.86, "pr_auc": 0.65},
        "churn_predictor": {"auc_roc": 0.81, "pr_auc": 0.58},
        "uplift_model": {"auuc": 0.06, "qini_coefficient": 0.12},
        "timing_optimizer": {"c_index": 0.72},
        "channel_selector": {"accuracy": 0.78, "macro_f1": 0.75},
    }
    fit_calls: list[str] = []

    def fake_import_trainer(model_name: str) -> type[BaseTabularTrainer]:
        class _StubTrainer(BaseTabularTrainer):
            def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
                super().__init__(model_name, schema_path)

            def fit(
                self,
                train_records: list[dict[str, Any]],
                eval_records: list[dict[str, Any]],
            ) -> dict[str, float]:
                self.validate_training_data(train_records)
                assert len(eval_records) > 0
                fit_calls.append(self.model_name)
                return passing_metrics[self.model_name]

            def save_artifact(self, output_dir: str | Path) -> Path:
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                artifact = out / f"{self.model_name}.stub"
                artifact.write_text(json.dumps({"model": self.model_name}), encoding="utf-8")
                return artifact

        return _StubTrainer

    monkeypatch.setattr("src.training.pipeline_runner._import_trainer", fake_import_trainer)

    config = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=model_dir,
        checkpoint_dir=cp_dir,
        schema_path=Path("configs/feature_schema.yaml"),
    )
    summary = run_training_pipeline(config)

    assert len(fit_calls) == 5
    assert set(summary["models"].keys()) == set(MODEL_REGISTRY.keys())
    for name, result in summary["models"].items():
        assert result["status"] == "completed"
        assert Path(result["artifact_path"]).exists()

    status = PipelineStatus(cp_dir / "pipeline_status.json")
    assert status.is_stage_done("quality_gates") is True
    for name in MODEL_REGISTRY:
        assert status.is_stage_done(f"train_{name}") is True

    # Second run with same checkpoint_dir must skip all 5 already-completed models
    fit_calls.clear()
    resumed = run_training_pipeline(config)
    assert fit_calls == []
    for name in MODEL_REGISTRY:
        assert resumed["models"][name]["status"] == "completed"


def test_pipeline_runner_records_failure_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    ml_dir = tmp_path / "processed" / "ml"
    llm_dir = tmp_path / "processed" / "llm"
    model_dir = tmp_path / "models"
    cp_dir = tmp_path / "checkpoints"

    generate_synthetic_demo_data(raw_dir, seed=29, n_users=30)
    run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=ml_dir,
        llm_output_dir=llm_dir,
        schema_path="configs/feature_schema.yaml",
    )

    def failing_import_trainer(model_name: str) -> type[BaseTabularTrainer]:
        class _BrokenTrainer(BaseTabularTrainer):
            def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
                super().__init__(model_name, schema_path)

            def fit(
                self,
                train_records: list[dict[str, Any]],
                eval_records: list[dict[str, Any]],
            ) -> dict[str, float]:
                raise RuntimeError("Simulated OOM during fit")

            def save_artifact(self, output_dir: str | Path) -> Path:
                raise AssertionError("Should not save artifact on failure")

        return _BrokenTrainer

    monkeypatch.setattr("src.training.pipeline_runner._import_trainer", failing_import_trainer)

    config = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=model_dir,
        checkpoint_dir=cp_dir,
        schema_path=Path("configs/feature_schema.yaml"),
        models_to_train=["intent_classifier"],
    )
    status = PipelineStatus(cp_dir / "pipeline_status.json")
    result = train_single_model("intent_classifier", config, status)

    assert result["status"] == "failed"
    assert "Simulated OOM" in result["error"]
    assert status.get_stage("train_intent_classifier")["status"] == "failed"
    assert status.is_stage_done("train_intent_classifier") is False


def test_trainers_load_yaml_hyperparameters_from_configs_ml() -> None:
    intent = IntentClassifierTrainer("configs/feature_schema.yaml")
    assert intent.default_hyperparameters["n_estimators"] == 1000
    assert intent.default_hyperparameters["max_depth"] == 8
    assert intent.default_hyperparameters["is_unbalance"] is False

    churn = ChurnPredictorTrainer("configs/feature_schema.yaml")
    assert churn.default_hyperparameters["n_estimators"] == 800
    assert churn.default_hyperparameters["subsample"] == 0.8
    assert churn.model_config["quality_gate"]["min_threshold"] == 0.70

    uplift = UpliftModelTrainer("configs/feature_schema.yaml")
    assert uplift.default_hyperparameters["n_estimators"] == 300

    timing = TimingOptimizerTrainer("configs/feature_schema.yaml")
    assert timing.default_hyperparameters["penalizer"] == 0.01
    assert timing.default_hyperparameters["l1_ratio"] == 0.0

    channel = ChannelSelectorTrainer("configs/feature_schema.yaml")
    assert channel.default_hyperparameters["n_estimators"] == 400


def test_uplift_qini_is_normalized_and_scale_invariant() -> None:
    tau = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1, 0.05, 0.01]
    t = [1, 1, 0, 0, 1, 0, 1, 0]
    y = [1, 1, 0, 0, 0, 0, 0, 0]

    q1 = UpliftModelTrainer._compute_qini(tau, y, t)
    q2 = UpliftModelTrainer._compute_qini(tau * 3, y * 3, t * 3)
    assert q1 > 0.0
    assert abs(q1 - q2) < 1e-3


def test_train_cli_exits_nonzero_on_failure(tmp_path: Path) -> None:
    import subprocess
    import sys

    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    out_dir = tmp_path / "models"

    res_single = subprocess.run(
        [
            sys.executable,
            "scripts/train_tabular.py",
            "--model",
            "intent_classifier",
            "--data-dir",
            str(empty_dir),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert res_single.returncode != 0

    res_all = subprocess.run(
        [
            sys.executable,
            "scripts/train_all.py",
            "--data-dir",
            str(empty_dir),
            "--output-dir",
            str(out_dir),
            "--models",
            "intent_classifier",
        ],
        capture_output=True,
        text=True,
    )
    assert res_all.returncode != 0


def test_timing_optimizer_covariate_transform_log1p_and_cyclic() -> None:
    import math

    timing = TimingOptimizerTrainer("configs/feature_schema.yaml")
    assert len(timing.TRANSFORMED_FEATURE_COLS) == 9

    rows = [
        {
            "abandon_hour": 23,
            "abandon_day_of_week": 6,
            "is_weekend": 1,
            "cart_total_value": 999.0,
            "prior_sessions_count": 4,
            "preferred_active_hour": 0,
            "hours_until_return": 12.5,
            "event_returned": 1,
        },
        {
            "abandon_hour": 0,
            "abandon_day_of_week": 0,
            "is_weekend": 0,
            "cart_total_value": 0.0,
            "prior_sessions_count": 0,
            "preferred_active_hour": 23,
            "hours_until_return": 48.0,
            "event_returned": 0,
        },
    ]

    transformed = timing._transform_covariates_records(rows, include_survival_targets=True)
    assert len(transformed) == 2
    assert set(transformed[0].keys()) == set(timing.TRANSFORMED_FEATURE_COLS) | {
        "hours_until_return",
        "event_returned",
    }

    # Verify log1p stabilization on heavy-tailed cart value & zero safety
    assert abs(transformed[0]["log_cart_total_value"] - math.log1p(999.0)) < 1e-6
    assert transformed[1]["log_cart_total_value"] == 0.0

    # Verify cyclic continuity: 23h and 0h are adjacent (cos ~ 1.0, distance small)
    d_cyc = math.hypot(
        transformed[0]["abandon_hour_sin"] - transformed[1]["abandon_hour_sin"],
        transformed[0]["abandon_hour_cos"] - transformed[1]["abandon_hour_cos"],
    )
    assert d_cyc < 0.30

    infer_only = timing._transform_covariates_records(rows[:1], include_survival_targets=False)
    assert "hours_until_return" not in infer_only[0]
    assert "event_returned" not in infer_only[0]


def test_intent_sliced_auc_helper() -> None:
    eval_records = [
        {"is_electronics": 1},
        {"is_electronics": 1},
        {"is_electronics": 0},
        {"is_electronics": 0},
    ]
    eval_y = [0, 1, 0, 1]
    preds = [0.1, 0.9, 0.2, 0.8]

    sliced = IntentClassifierTrainer._compute_sliced_auc(eval_records, eval_y, preds)
    assert sliced["auc_electronics"] == 1.0
    assert sliced["auc_non_electronics"] == 1.0


def test_mlflow_run_logging_and_metrics_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.utils.mlflow_config import log_run_to_mlflow

    mlruns_dir = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")  # Unreachable server -> must fallback safely

    artifact_file = tmp_path / "dummy_model.txt"
    artifact_file.write_text("weights", encoding="utf-8")

    run_info = log_run_to_mlflow(
        experiment_key="intent_classifier",
        run_name="unit-test-run",
        params={"n_estimators": 100},
        metrics={"auc_roc": 0.88},
        artifact_paths=[artifact_file],
    )
    assert run_info["experiment_name"] == "cart-abandon/ml/intent-classifier"
    assert "run_id" in run_info
    assert any((mlruns_dir / "runs").glob("intent_classifier_*.json"))

    # Also verify run_training_pipeline writes latest_eval_metrics.json
    raw_dir = tmp_path / "raw"
    ml_dir = tmp_path / "processed" / "ml"
    llm_dir = tmp_path / "processed" / "llm"
    model_dir = tmp_path / "models"
    generate_synthetic_demo_data(raw_dir, seed=9, n_users=40)
    run_feature_pipeline(raw_dir=raw_dir, ml_output_dir=ml_dir, llm_output_dir=llm_dir)

    def stub_import(model_name: str) -> type[BaseTabularTrainer]:
        class _Stub(BaseTabularTrainer):
            def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
                super().__init__(model_name, schema_path)

            def fit(self, train_records: list[dict[str, Any]], eval_records: list[dict[str, Any]]) -> dict[str, float]:
                return {"auc_roc": 0.85, "auuc": 0.05, "c_index": 0.70, "accuracy": 0.75}

            def save_artifact(self, output_dir: str | Path) -> Path:
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                p = out / f"{self.model_name}.stub"
                p.write_text("ok", encoding="utf-8")
                return p

        return _Stub

    monkeypatch.setattr("src.training.pipeline_runner._import_trainer", stub_import)
    summary = run_training_pipeline(
        TrainingConfig(
            data_dir=ml_dir,
            model_output_dir=model_dir,
            models_to_train=["intent_classifier", "churn_predictor"],
        )
    )
    latest_metrics_path = ml_dir / "latest_eval_metrics.json"
    assert latest_metrics_path.exists()
    payload = json.loads(latest_metrics_path.read_text(encoding="utf-8"))
    assert "intent_classifier" in payload
    assert "churn_predictor" in payload
    assert "mlflow" in summary["models"]["intent_classifier"]


def test_pipeline_runner_force_retrain_and_mlflow_lineage_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.training.pipeline_runner import TrainingConfig, run_training_pipeline
    from src.utils.storage import write_tabular_records

    ml_dir = tmp_path / "processed" / "Abadon_data_preprocess_v1" / "ml"
    model_dir = tmp_path / "models" / "Abadon_data_preprocess_v1"
    ckpt_dir = model_dir / "checkpoints"
    mlruns_dir = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_LOCAL_DIR", str(mlruns_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")

    write_tabular_records([{"x": 1}], ml_dir / "intent_train.parquet")
    write_tabular_records([{"x": 1}], ml_dir / "intent_eval.parquet")

    fit_calls: list[int] = []

    class _CountingStubTrainer:
        def __init__(self, schema_path: str = "configs/feature_schema.yaml") -> None:
            self.registry = type("R", (), {"schema_version": "1.1.0"})()

        def fit(self, train_records: list[dict], eval_records: list[dict]) -> dict[str, float]:
            fit_calls.append(1)
            return {"auc_roc": 0.88}

        def save_artifact(self, out: Path) -> Path:
            out.mkdir(parents=True, exist_ok=True)
            p = out / "stub.bin"
            p.write_text("ok", encoding="utf-8")
            return p

    monkeypatch.setattr("src.training.pipeline_runner._import_trainer", lambda _m: _CountingStubTrainer)

    cfg = TrainingConfig(
        data_dir=ml_dir,
        model_output_dir=model_dir,
        checkpoint_dir=ckpt_dir,
        models_to_train=["intent_classifier"],
        enable_mlflow=True,
        raw_version="Abadon_data_raw_v1",
        preprocess_version="Abadon_data_preprocess_v1",
        data_lineage_run_id="lineage123",
        force_retrain=False,
    )
    run_training_pipeline(cfg)
    assert len(fit_calls) == 1

    # Second run without force_retrain skips completed stage
    run_training_pipeline(cfg)
    assert len(fit_calls) == 1

    # Third run WITH force_retrain=True resets checkpoint and retrains
    cfg_force = TrainingConfig(**{**cfg.__dict__, "force_retrain": True})
    summary = run_training_pipeline(cfg_force)
    assert len(fit_calls) == 2
    assert summary["preprocess_version"] == "Abadon_data_preprocess_v1"

    run_files = list((mlruns_dir / "runs").glob("intent_classifier_*.json"))
    saved = json.loads(run_files[0].read_text(encoding="utf-8"))
    assert saved["run_name"] == "train-intent_classifier-Abadon_data_preprocess_v1"
    assert saved["params"]["raw_version"] == "Abadon_data_raw_v1"
    assert saved["params"]["preprocess_version"] == "Abadon_data_preprocess_v1"
    assert saved["tags"]["data_lineage_run_id"] == "lineage123"
