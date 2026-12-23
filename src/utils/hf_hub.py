"""Gate-safe HuggingFace Hub publisher for versioned models and preprocessed datasets."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.ml_metrics import QUALITY_GATES

logger = logging.getLogger(__name__)

try:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]
except ImportError:
    HfApi = None  # type: ignore[assignment]

_SMOKE_MANIFEST_FILENAMES = ("adapter_config_manifest.json", "dpo_adapter_manifest.json")


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_private(private: bool | None) -> bool:
    if private is not None:
        return private
    return _parse_bool_env("HF_PRIVATE", True)


def _create_hf_api(token: str) -> Any:
    api_cls = HfApi
    if api_cls is None:
        from huggingface_hub import HfApi as _HfApi  # type: ignore[import-not-found]

        api_cls = _HfApi
    return api_cls(token=token)


def _has_smoke_manifest(model_dir: Path) -> bool:
    for filename in _SMOKE_MANIFEST_FILENAMES:
        manifest_path = model_dir / filename
        if not manifest_path.exists():
            continue
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(
                "Skipping %s because manifest %s could not be parsed as JSON: %s",
                model_dir.name,
                manifest_path,
                exc,
            )
            return True
        if not isinstance(payload, dict):
            logger.warning(
                "Skipping %s because manifest %s is not a JSON object",
                model_dir.name,
                manifest_path,
            )
            return True
        if str(payload.get("mode", "")).strip().lower() == "smoke":
            return True
    return False


def _model_passes_gate(
    model_name: str,
    evaluated_models: dict[str, dict[str, Any]] | None,
) -> bool:
    if evaluated_models is None or model_name not in QUALITY_GATES:
        return True
    if model_name not in evaluated_models:
        return False
    metric_key, threshold, _is_blocking = QUALITY_GATES[model_name]
    actual = float(evaluated_models[model_name].get(metric_key, 0.0))
    return actual >= threshold


def _build_model_card_summary(
    preprocess_version: str,
    uploaded_models: list[str],
    skipped_failed_gate_models: list[str],
    skipped_unevaluated_models: list[str],
    skipped_smoke_models: list[str],
    evaluated_models: dict[str, dict[str, Any]] | None,
    lineage_manifest: dict[str, Any] | None,
) -> str:
    lines = [
        f"# Model Artifacts — `{preprocess_version}`",
        "",
        f"- **Generated at (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Uploaded (gate-passing) models:** {', '.join(uploaded_models) or 'none'}",
        f"- **Skipped (failed quality gate):** {', '.join(skipped_failed_gate_models) or 'none'}",
    ]
    if skipped_unevaluated_models:
        lines.append(
            f"- **Skipped (unevaluated, missing metrics):** {', '.join(skipped_unevaluated_models)}"
        )
    if skipped_smoke_models:
        lines.append(f"- **Skipped (smoke-mode stubs):** {', '.join(skipped_smoke_models)}")
    if lineage_manifest:
        lines.extend(["", "## Lineage", ""])
        for key, value in lineage_manifest.items():
            lines.append(f"- `{key}`: {value}")
    if evaluated_models:
        lines.extend(["", "## Evaluation Metrics", "", "| Model | Metrics |", "|---|---|"])
        for model_name in sorted(evaluated_models):
            metrics_str = ", ".join(
                f"{k}={v}" for k, v in evaluated_models[model_name].items()
            )
            lines.append(f"| `{model_name}` | {metrics_str} |")
    lines.append("")
    return "\n".join(lines)


def publish_version_models_to_hf(
    model_version_dir: str | Path,
    preprocess_version: str,
    evaluated_models: dict[str, dict[str, Any]] | None = None,
    lineage_manifest: dict[str, Any] | None = None,
    execution_mode: str = "production",
    repo_id: str | None = None,
    token: str | None = None,
    private: bool | None = None,
    api_client: Any = None,
) -> dict[str, Any]:
    """Upload only quality-gate-passing model subdirectories to HuggingFace Hub.

    Refuses smoke-mode runs and smoke-mode LLM stub manifests. Degrades cleanly
    to ``status="skipped"`` when ``HF_TOKEN`` or ``HF_MODEL_REPO_ID`` is missing
    or ``huggingface_hub`` is not installed.
    """
    if str(execution_mode).strip().lower() == "smoke":
        return {
            "status": "skipped_smoke_mode",
            "reason": "execution_mode=smoke",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    if lineage_manifest and str(lineage_manifest.get("mode", "")).strip().lower() == "smoke":
        return {
            "status": "skipped_smoke_mode",
            "reason": "lineage_manifest.mode=smoke",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    resolved_token = (token if token is not None else os.getenv("HF_TOKEN", "")).strip()
    resolved_repo = (repo_id if repo_id is not None else os.getenv("HF_MODEL_REPO_ID", "")).strip()
    if not resolved_token or not resolved_repo:
        return {
            "status": "skipped",
            "reason": "missing_hf_credentials_or_repo_id",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
        }

    version_dir = Path(model_version_dir)
    if not version_dir.is_dir():
        return {
            "status": "skipped",
            "reason": f"model_version_dir_not_found: {version_dir}",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
            "skipped_unevaluated_models": [],
        }

    candidate_dirs = sorted(
        d
        for d in version_dir.iterdir()
        if d.is_dir() and d.name != "checkpoints" and not d.name.startswith("_")
    )

    passing_dirs: list[Path] = []
    failed_dirs: list[Path] = []
    skipped_unevaluated_models: list[str] = []
    skipped_smoke_models: list[str] = []

    for model_dir in candidate_dirs:
        if _has_smoke_manifest(model_dir):
            skipped_smoke_models.append(model_dir.name)
            continue
        if (
            evaluated_models is not None
            and model_dir.name in QUALITY_GATES
            and model_dir.name not in evaluated_models
        ):
            skipped_unevaluated_models.append(model_dir.name)
            continue
        if _model_passes_gate(model_dir.name, evaluated_models):
            passing_dirs.append(model_dir)
        else:
            failed_dirs.append(model_dir)

    if not passing_dirs and not failed_dirs and not skipped_unevaluated_models and skipped_smoke_models:
        return {
            "status": "skipped_smoke_mode",
            "reason": "smoke_manifest_detected",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": [],
            "skipped_unevaluated_models": [],
            "skipped_smoke_models": skipped_smoke_models,
        }

    upload_failed = _parse_bool_env("HF_UPLOAD_FAILED_CANDIDATES", False)
    skipped_failed_gate_models = [d.name for d in failed_dirs]
    if not passing_dirs and not (upload_failed and failed_dirs):
        return {
            "status": "no_passing_models",
            "repo_id": resolved_repo,
            "url": None,
            "uploaded_models": [],
            "skipped_failed_gate_models": skipped_failed_gate_models,
            "skipped_unevaluated_models": skipped_unevaluated_models,
            "skipped_smoke_models": skipped_smoke_models,
            "failed_candidates_uploaded": [],
            "commit_oid": None,
        }

    try:
        api = api_client if api_client is not None else _create_hf_api(resolved_token)
    except ImportError:
        return {
            "status": "skipped",
            "reason": "huggingface_hub_not_installed",
            "preprocess_version": preprocess_version,
            "uploaded_models": [],
            "skipped_failed_gate_models": skipped_failed_gate_models,
            "skipped_unevaluated_models": skipped_unevaluated_models,
            "skipped_smoke_models": skipped_smoke_models,
        }

    resolved_private = _resolve_private(private)
    repo_url = api.create_repo(
        repo_id=resolved_repo,
        repo_type="model",
        private=resolved_private,
        exist_ok=True,
    )

    uploaded_models: list[str] = []
    failed_candidates_uploaded: list[str] = []
    last_commit_oid: str | None = None

    for model_dir in passing_dirs:
        commit_info = api.upload_folder(
            folder_path=str(model_dir),
            path_in_repo=f"{preprocess_version}/{model_dir.name}",
            repo_id=resolved_repo,
            repo_type="model",
        )
        uploaded_models.append(model_dir.name)
        oid = getattr(commit_info, "oid", None)
        if oid is not None:
            last_commit_oid = str(oid)

    if upload_failed:
        for model_dir in failed_dirs:
            commit_info = api.upload_folder(
                folder_path=str(model_dir),
                path_in_repo=f"{preprocess_version}/_failed_gate/{model_dir.name}",
                repo_id=resolved_repo,
                repo_type="model",
            )
            failed_candidates_uploaded.append(model_dir.name)
            oid = getattr(commit_info, "oid", None)
            if oid is not None:
                last_commit_oid = str(oid)

    card_path = version_dir / "model_card_summary.md"
    card_path.write_text(
        _build_model_card_summary(
            preprocess_version=preprocess_version,
            uploaded_models=uploaded_models,
            skipped_failed_gate_models=skipped_failed_gate_models,
            skipped_unevaluated_models=skipped_unevaluated_models,
            skipped_smoke_models=skipped_smoke_models,
            evaluated_models=evaluated_models,
            lineage_manifest=lineage_manifest,
        ),
        encoding="utf-8",
    )
    if hasattr(api, "upload_file"):
        card_commit = api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo=f"{preprocess_version}/model_card_summary.md",
            repo_id=resolved_repo,
            repo_type="model",
        )
        oid = getattr(card_commit, "oid", None)
        if oid is not None:
            last_commit_oid = str(oid)

    return {
        "status": "uploaded" if uploaded_models else "no_passing_models",
        "repo_id": resolved_repo,
        "url": repo_url,
        "uploaded_models": uploaded_models,
        "skipped_failed_gate_models": skipped_failed_gate_models,
        "skipped_unevaluated_models": skipped_unevaluated_models,
        "skipped_smoke_models": skipped_smoke_models,
        "failed_candidates_uploaded": failed_candidates_uploaded,
        "commit_oid": last_commit_oid,
    }


def push_preprocessed_dataset_to_hf(
    preprocess_dir: str | Path,
    preprocess_version: str,
    repo_id: str | None = None,
    token: str | None = None,
    private: bool | None = None,
    api_client: Any = None,
) -> dict[str, Any]:
    """Upload a versioned preprocessed dataset folder to a private HF dataset repo."""
    resolved_token = (token if token is not None else os.getenv("HF_TOKEN", "")).strip()
    resolved_repo = (repo_id if repo_id is not None else os.getenv("HF_DATASET_REPO_ID", "")).strip()
    if not resolved_token or not resolved_repo:
        return {
            "status": "skipped",
            "reason": "missing_hf_credentials_or_dataset_repo_id",
            "preprocess_version": preprocess_version,
        }

    dir_path = Path(preprocess_dir)
    if not dir_path.exists():
        return {
            "status": "skipped",
            "reason": f"preprocess_dir_not_found: {dir_path}",
            "preprocess_version": preprocess_version,
        }

    try:
        api = api_client if api_client is not None else _create_hf_api(resolved_token)
    except ImportError:
        return {
            "status": "skipped",
            "reason": "huggingface_hub_not_installed",
            "preprocess_version": preprocess_version,
        }

    resolved_private = _resolve_private(private)
    repo_url = api.create_repo(
        repo_id=resolved_repo,
        repo_type="dataset",
        private=resolved_private,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(dir_path),
        path_in_repo=preprocess_version,
        repo_id=resolved_repo,
        repo_type="dataset",
    )
    oid = getattr(commit_info, "oid", None)
    return {
        "status": "uploaded",
        "repo_id": resolved_repo,
        "url": repo_url,
        "path_in_repo": preprocess_version,
        "commit_oid": str(oid) if oid is not None else None,
    }


def pull_preprocessed_dataset_from_hf(
    data_root: str | Path,
    preprocess_version: str,
    repo_id: str | None = None,
    token: str | None = None,
    api_client: Any = None,
) -> dict[str, Any]:
    """Download a versioned preprocessed dataset subfolder from HuggingFace Hub."""
    resolved_token = (token if token is not None else os.getenv("HF_TOKEN", "")).strip()
    resolved_repo = (repo_id if repo_id is not None else os.getenv("HF_DATASET_REPO_ID", "")).strip()
    if not resolved_token or not resolved_repo:
        return {
            "status": "skipped",
            "reason": "missing_hf_credentials_or_dataset_repo_id",
            "preprocess_version": preprocess_version,
        }

    target_root = Path(data_root)
    target_root.mkdir(parents=True, exist_ok=True)

    if api_client is not None and hasattr(api_client, "snapshot_download"):
        local_dir = api_client.snapshot_download(
            repo_id=resolved_repo,
            repo_type="dataset",
            local_dir=str(target_root),
            allow_patterns=[f"{preprocess_version}/**"],
            token=resolved_token,
        )
    else:
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError:
            return {
                "status": "skipped",
                "reason": "huggingface_hub_not_installed",
                "preprocess_version": preprocess_version,
            }
        local_dir = snapshot_download(
            repo_id=resolved_repo,
            repo_type="dataset",
            local_dir=str(target_root),
            allow_patterns=[f"{preprocess_version}/**"],
            token=resolved_token,
        )

    return {
        "status": "downloaded",
        "repo_id": resolved_repo,
        "preprocess_version": preprocess_version,
        "local_dir": str(local_dir),
    }
