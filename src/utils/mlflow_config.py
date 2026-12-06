"""Unified MLflow tracking & Model Registry configuration (Local, Docker, Colab, Cloud)."""

from __future__ import annotations

import argparse
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_EXPERIMENTS: dict[str, str] = {
    "intent_classifier": "cart-abandon/ml/intent-classifier",
    "churn_predictor": "cart-abandon/ml/churn-predictor",
    "uplift_model": "cart-abandon/ml/uplift-model",
    "timing_optimizer": "cart-abandon/ml/timing-optimizer",
    "channel_selector": "cart-abandon/ml/channel-selector",
    "llm_sft": "cart-abandon/llm/sft-finetune",
    "llm_dpo": "cart-abandon/llm/dpo-alignment",
}


def get_tracking_uri() -> str:
    """Return configured MLflow tracking URI, defaulting to local ./mlruns directory."""
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    local_dir = Path(os.getenv("MLFLOW_LOCAL_DIR", "mlruns")).resolve()
    return local_dir.as_uri()


def _resolve_local_manifest_dir(resolved_uri: str) -> Path:
    if resolved_uri.startswith("file:///"):
        return Path(resolved_uri.replace("file:///", ""))
    return Path(os.getenv("MLFLOW_LOCAL_DIR", "mlruns"))


def initialize_experiments(tracking_uri: str | None = None) -> dict[str, str]:
    """Ensure all 7 project experiments exist in MLflow (or local manifest fallback)."""
    resolved_uri = tracking_uri or get_tracking_uri()
    created: dict[str, str] = {}

    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        import mlflow  # type: ignore[import-untyped]

        mlflow.set_tracking_uri(resolved_uri)
        for key, exp_name in DEFAULT_EXPERIMENTS.items():
            exp = mlflow.get_experiment_by_name(exp_name)
            exp_id = exp.experiment_id if exp else mlflow.create_experiment(exp_name)
            created[key] = str(exp_id)
        return created
    except Exception:
        manifest_dir = _resolve_local_manifest_dir(resolved_uri)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "experiments_manifest.json"
        for idx, (key, _exp_name) in enumerate(DEFAULT_EXPERIMENTS.items(), start=1):
            created[key] = f"local-exp-{idx:02d}"
        manifest_payload: dict[str, Any] = {
            "tracking_uri": resolved_uri,
            "initialized_at": datetime.now(timezone.utc).isoformat(),
            "mode": "local_manifest_fallback",
            "experiments": {
                key: {"name": DEFAULT_EXPERIMENTS[key], "id": created[key]} for key in created
            },
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        return created


def log_run_to_mlflow(
    experiment_key: str,
    run_name: str,
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    artifact_paths: list[str | Path] | None = None,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
) -> dict[str, str]:
    """Log parameters, metrics, and artifacts to MLflow with resilient offline JSON fallback."""
    resolved_uri = tracking_uri or get_tracking_uri()
    exp_name = DEFAULT_EXPERIMENTS.get(experiment_key, experiment_key)
    clean_params = {str(k): str(v) for k, v in (params or {}).items()}
    clean_metrics = {
        str(k): float(v)
        for k, v in (metrics or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    }
    clean_tags = {str(k): str(v) for k, v in (tags or {}).items()}
    existing_artifacts = [Path(p) for p in (artifact_paths or []) if Path(p).exists()]

    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        import mlflow  # type: ignore[import-untyped]

        mlflow.set_tracking_uri(resolved_uri)
        exp = mlflow.get_experiment_by_name(exp_name)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(exp_name)

        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            if clean_tags:
                mlflow.set_tags(clean_tags)
            if clean_params:
                mlflow.log_params(clean_params)
            if clean_metrics:
                mlflow.log_metrics(clean_metrics)
            for art_path in existing_artifacts:
                if art_path.is_dir():
                    mlflow.log_artifacts(str(art_path), artifact_path=art_path.name)
                else:
                    mlflow.log_artifact(str(art_path))
            return {
                "mode": "mlflow",
                "run_id": str(run.info.run_id),
                "experiment_name": exp_name,
                "tracking_uri": resolved_uri,
            }
    except Exception:
        runs_dir = _resolve_local_manifest_dir(resolved_uri) / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:12]
        safe_key = experiment_key.replace("/", "_")
        run_file = runs_dir / f"{safe_key}_{run_id}.json"
        record = {
            "run_id": run_id,
            "run_name": run_name,
            "experiment_name": exp_name,
            "tracking_uri": resolved_uri,
            "mode": "local_fallback",
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "params": clean_params,
            "metrics": clean_metrics,
            "tags": clean_tags,
            "artifacts": [str(p) for p in existing_artifacts],
        }
        run_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "mode": "local_fallback",
            "run_id": run_id,
            "experiment_name": exp_name,
            "run_file": str(run_file),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize MLflow experiments for Cart Abandonment AI")
    parser.add_argument("--init", action="store_true", help="Create all standard MLflow experiments")
    parser.add_argument("--tracking-uri", type=str, default=None, help="Override MLFLOW_TRACKING_URI")
    args = parser.parse_args()

    if args.init:
        exps = initialize_experiments(args.tracking_uri)
        print(f"Initialized {len(exps)} MLflow experiments (URI: {args.tracking_uri or get_tracking_uri()}):")
        for key, exp_id in exps.items():
            print(f"  - {DEFAULT_EXPERIMENTS[key]} (id={exp_id})")


if __name__ == "__main__":
    main()
