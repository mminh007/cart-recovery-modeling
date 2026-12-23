"""Training pipeline orchestrator with checkpoint/resume support.

Designed for the 3-Gmail Colab rotation workflow:
1. Gmail-1: Start training, save checkpoints to Google Drive
2. Gmail-1 crashes or runs out of compute time
3. Gmail-2: Mount same Drive, resume from last checkpoint
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_prep.chunked_io import PipelineStatus
from src.evaluation.ml_metrics import check_all_quality_gates
from src.utils.mlflow_config import log_run_to_mlflow
from src.utils.wandb_tracker import WandbRunContext


@dataclass
class TrainingConfig:
    """Configuration for a training pipeline run."""
    
    data_dir: Path = Path("data/processed/ml")
    model_output_dir: Path = Path("models")
    checkpoint_dir: Path | None = None  # Google Drive path for Colab
    schema_path: Path = Path("configs/feature_schema.yaml")
    models_to_train: list[str] = field(default_factory=lambda: [
        "intent_classifier",
        "churn_predictor",
        "uplift_model",
        "timing_optimizer",
        "channel_selector",
    ])
    skip_quality_gate_check: bool = False
    enable_mlflow: bool = True
    enable_wandb: bool = True
    metrics_output_path: Path | None = None
    raw_version: str | None = None
    preprocess_version: str | None = None
    data_lineage_run_id: str | None = None
    force_retrain: bool = False


# Mapping from model name to (TrainerClass import path, train_file, eval_file)
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "intent_classifier": {
        "module": "src.ml_models.intent_classifier",
        "class": "IntentClassifierTrainer",
        "train_file": "intent_train.parquet",
        "eval_file": "intent_eval.parquet",
    },
    "churn_predictor": {
        "module": "src.ml_models.churn_predictor",
        "class": "ChurnPredictorTrainer",
        "train_file": "churn_train.parquet",
        "eval_file": "churn_eval.parquet",
    },
    "uplift_model": {
        "module": "src.ml_models.uplift_model",
        "class": "UpliftModelTrainer",
        "train_file": "uplift_train.parquet",
        "eval_file": "uplift_eval.parquet",
    },
    "timing_optimizer": {
        "module": "src.ml_models.timing_optimizer",
        "class": "TimingOptimizerTrainer",
        "train_file": "timing_train.parquet",
        "eval_file": "timing_eval.parquet",
    },
    "channel_selector": {
        "module": "src.ml_models.channel_selector",
        "class": "ChannelSelectorTrainer",
        "train_file": "channel_train.parquet",
        "eval_file": "channel_eval.parquet",
    },
}


def _import_trainer(model_name: str) -> type:
    """Dynamically import trainer class to avoid loading all ML libs upfront."""
    import importlib
    info = MODEL_REGISTRY[model_name]
    mod = importlib.import_module(info["module"])
    return getattr(mod, info["class"])


def train_single_model(
    model_name: str,
    config: TrainingConfig,
    pipeline_status: PipelineStatus | None = None,
) -> dict[str, Any]:
    """Train a single model with checkpoint support.
    
    Returns dict with model_name, metrics, artifact_path, and status.
    """
    stage_name = f"train_{model_name}"
    
    # Check if already completed
    if pipeline_status and pipeline_status.is_stage_done(stage_name):
        print(f"[Pipeline] Skipping {model_name} — already completed")
        return pipeline_status.get_stage(stage_name)
    
    if pipeline_status:
        pipeline_status.update_stage(stage_name, "running")
    
    print(f"\n{'='*60}")
    print(f"[Pipeline] Training {model_name}...")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Load data
        from src.utils.storage import read_tabular_dataframe
        info = MODEL_REGISTRY[model_name]
        train_path = config.data_dir / info["train_file"]
        eval_path = config.data_dir / info["eval_file"]
        
        print(f"  Loading {train_path}...")
        train_records = read_tabular_dataframe(train_path)
        eval_records = read_tabular_dataframe(eval_path)
        print(f"  Train: {len(train_records):,} rows | Eval: {len(eval_records):,} rows")
        
        # Train
        TrainerClass = _import_trainer(model_name)
        trainer = TrainerClass(schema_path=str(config.schema_path))
        lineage_meta = {
            k: v
            for k, v in {
                "raw_version": config.raw_version,
                "preprocess_version": config.preprocess_version,
                "data_lineage_run_id": config.data_lineage_run_id,
            }.items()
            if v
        }
        run_name = (
            f"train-{model_name}-{config.preprocess_version}"
            if config.preprocess_version
            else f"train-{model_name}"
        )
        run_params = {
            **getattr(trainer, "default_hyperparameters", {}),
            "train_rows": len(train_records),
            "eval_rows": len(eval_records),
            "schema_version": trainer.registry.schema_version,
            **lineage_meta,
        }
        wb_tags = ["tabular_ml", model_name] + (
            [config.preprocess_version] if config.preprocess_version else []
        )
        wandb_run_id: str | None = None
        wandb_run_url: str | None = None
        with WandbRunContext(
            run_name=run_name,
            job_type="tabular_ml",
            config=run_params,
            tags=wb_tags,
            group=config.preprocess_version,
            enabled=config.enable_wandb,
        ) as wb:
            if model_name in ("intent_classifier", "channel_selector"):
                extra_callbacks = wb.get_lightgbm_callbacks()
            elif model_name == "churn_predictor":
                extra_callbacks = wb.get_xgboost_callbacks()
            else:
                extra_callbacks = []

            if extra_callbacks:
                metrics = trainer.fit(train_records, eval_records, extra_callbacks=extra_callbacks)
            else:
                metrics = trainer.fit(train_records, eval_records)

            elapsed = round(time.time() - start_time, 1)
            wb.log_metrics({**metrics, "elapsed_seconds": elapsed})
            wandb_run_id = wb.run_id
            wandb_run_url = wb.run_url

        print(f"  Metrics: {metrics}")
        print(f"  Training time: {elapsed}s")

        # Save artifact
        model_dir = config.model_output_dir / model_name
        artifact_path = trainer.save_artifact(model_dir)
        print(f"  Artifact saved: {artifact_path}")

        mlflow_info: dict[str, str] | None = None
        if config.enable_mlflow:
            mlflow_tags = {"pipeline": "tabular_ml", "model_name": model_name, **lineage_meta}
            if wandb_run_id:
                mlflow_tags["wandb_run_id"] = wandb_run_id
            if wandb_run_url:
                mlflow_tags["wandb_run_url"] = wandb_run_url
            mlflow_info = log_run_to_mlflow(
                experiment_key=model_name,
                run_name=run_name,
                params=run_params,
                metrics={**metrics, "elapsed_seconds": elapsed},
                artifact_paths=[model_dir, config.schema_path],
                tags=mlflow_tags,
            )
            print(f"  MLflow ({mlflow_info['mode']}): run_id={mlflow_info['run_id']}")

        result: dict[str, Any] = {
            "status": "completed",
            "model_name": model_name,
            "metrics": metrics,
            "artifact_path": str(artifact_path),
            "train_rows": len(train_records),
            "eval_rows": len(eval_records),
            "elapsed_seconds": elapsed,
        }
        if mlflow_info is not None:
            result["mlflow"] = mlflow_info
        if wandb_run_id:
            result["wandb_run_id"] = wandb_run_id
        if wandb_run_url:
            result["wandb_run_url"] = wandb_run_url

        if pipeline_status:
            stage_payload = {k: v for k, v in result.items() if k != "status"}
            pipeline_status.update_stage(stage_name, "completed", **stage_payload)

        # Free memory
        del train_records, eval_records, trainer
        gc.collect()

        return result

    except Exception as e:
        error_result = {
            "status": "failed",
            "model_name": model_name,
            "error": str(e),
            "elapsed_seconds": round(time.time() - start_time, 1),
        }
        if pipeline_status:
            stage_payload = {k: v for k, v in error_result.items() if k != "status"}
            pipeline_status.update_stage(stage_name, "failed", **stage_payload)
        print(f"  ❌ FAILED: {e}")
        return error_result


def run_training_pipeline(config: TrainingConfig) -> dict[str, Any]:
    """Run the full training pipeline with checkpoint/resume support.
    
    Can be interrupted and resumed from any Gmail account with the same Drive.
    """
    # Initialize pipeline status (on Drive for cross-session persistence)
    status_path = (config.checkpoint_dir or config.model_output_dir) / "pipeline_status.json"
    pipeline_status = PipelineStatus(status_path)

    if config.force_retrain:
        stages_to_reset = [f"train_{m}" for m in config.models_to_train] + ["quality_gates"]
        pipeline_status.reset_stages(stages_to_reset)

    print(f"[Pipeline] Starting training pipeline")
    print(f"  Models to train: {config.models_to_train}")
    print(f"  Data dir: {config.data_dir}")
    print(f"  Status file: {status_path}")
    
    # Check which models are already done
    remaining = [
        m for m in config.models_to_train 
        if not pipeline_status.is_stage_done(f"train_{m}")
    ]
    if remaining != config.models_to_train:
        done = set(config.models_to_train) - set(remaining)
        print(f"  Already completed: {done}")
        print(f"  Remaining: {remaining}")
    
    # Train each model
    all_results = {}
    for model_name in config.models_to_train:
        result = train_single_model(model_name, config, pipeline_status)
        all_results[model_name] = result
    
    # Quality gate check
    evaluated = {}
    for model_name, result in all_results.items():
        if result.get("status") == "completed" and "metrics" in result:
            evaluated[model_name] = result["metrics"]
    
    metrics_file_path: Path | None = None
    if evaluated:
        metrics_file_path = config.metrics_output_path or (
            Path(config.data_dir) / "latest_eval_metrics.json"
        )
        metrics_file_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_file_path.write_text(
            json.dumps(evaluated, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    gate_results: dict[str, Any] | None = None
    if evaluated and not config.skip_quality_gate_check:
        gate_results = check_all_quality_gates(evaluated, raise_on_blocking_failure=False)
        pipeline_status.update_stage(
            "quality_gates",
            "completed" if gate_results["all_blocking_passed"] else "failed",
            **gate_results,
        )
        print(
            f"\n[Pipeline] Quality Gates: "
            f"{'✅ ALL PASSED' if gate_results['all_blocking_passed'] else '❌ FAILURES DETECTED'}"
        )
        if gate_results.get("blocking_failures"):
            for f in gate_results["blocking_failures"]:
                print(f"  ❌ {f}")

    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "raw_version": config.raw_version,
        "preprocess_version": config.preprocess_version,
        "data_lineage_run_id": config.data_lineage_run_id,
        "models": all_results,
        "quality_gates": gate_results,
        "status_file": str(status_path),
        "metrics_file": str(metrics_file_path) if metrics_file_path else None,
    }

    return summary
