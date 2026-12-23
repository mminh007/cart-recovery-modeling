"""Base interface for all Tabular ML trainers enforcing FeatureSchemaRegistry contracts."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from src.utils.config_loader import load_yaml_config
from src.utils.feature_schema import FeatureSchemaRegistry, ModelFeatureSpec

TabularInput = Any  # pd.DataFrame | list[dict[str, Any]]

logger = logging.getLogger(__name__)


def detect_xgboost_device(use_gpu: str | None = None) -> str:
    """Detect whether CUDA GPU acceleration is available for XGBoost (returns 'cuda' or 'cpu')."""
    setting = (use_gpu if use_gpu is not None else os.getenv("USE_GPU", "auto")).strip().lower()
    if setting in {"false", "0", "no", "off"}:
        return "cpu"

    try:
        import torch  # type: ignore[import-untyped]

        if bool(torch.cuda.is_available()):
            return "cuda"
    except Exception:
        pass

    try:
        if shutil.which("nvidia-smi"):
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return "cuda"
    except Exception:
        pass

    return "cpu"


def fit_with_gpu_fallback(
    fit_fn: Callable[[dict[str, Any]], Any],
    params: dict[str, Any],
    gpu_device_key: str = "device",
    cpu_device_value: str = "cpu",
) -> Any:
    """Run ``fit_fn(params)`` and auto-fallback once to multi-core CPU if GPU initialization fails."""
    try:
        return fit_fn(dict(params))
    except Exception as exc:
        device_val = params.get(gpu_device_key)
        if device_val is None or device_val == cpu_device_value:
            raise
        logger.warning(
            "GPU fit failed with %s=%r (%s); falling back to %s=%r, n_jobs=-1",
            gpu_device_key,
            device_val,
            exc,
            gpu_device_key,
            cpu_device_value,
        )
        fallback_params = dict(params)
        fallback_params[gpu_device_key] = cpu_device_value
        fallback_params["n_jobs"] = -1
        return fit_fn(fallback_params)


class BaseTabularTrainer(ABC):
    """Contract-enforcing base class for LightGBM, XGBoost, CausalML, and Lifelines trainers."""

    def __init__(
        self,
        model_name: str,
        schema_path: str | Path = "configs/feature_schema.yaml",
        config_path: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.schema_path = Path(schema_path)
        self.registry = FeatureSchemaRegistry.from_yaml(self.schema_path)
        self.spec: ModelFeatureSpec = self.registry.get(model_name)
        self.model_config: dict[str, Any] = self._load_model_config(config_path)
        self.default_hyperparameters: dict[str, Any] = dict(
            self.model_config.get("hyperparameters", {})
        )

    def _load_model_config(self, config_path: str | Path | None) -> dict[str, Any]:
        candidate = (
            Path(config_path)
            if config_path is not None
            else self.schema_path.parent / "ml" / f"{self.model_name}.yaml"
        )
        if candidate.exists():
            return load_yaml_config(candidate)
        return {}

    def to_validated_dataframe(self, data: TabularInput, require_target: bool = True) -> Any:
        """Validate tabular input (DataFrame or list[dict]) against schema contract.

        Returns a validated DataFrame when pandas is installed (or the original duck-typed
        DataFrame / list[dict] when pandas is absent).
        """
        if isinstance(data, list):
            errors = self.spec.validate_records(data, require_target=require_target)
            if errors:
                raise ValueError(
                    f"[{self.model_name}] Training data failed schema contract: {errors[:5]}"
                )
            try:
                import pandas as pd  # type: ignore[import-untyped]

                return pd.DataFrame(data)
            except ImportError:
                return data

        if hasattr(data, "columns"):
            errors = self.spec.validate_dataframe(data, require_target=require_target)
            if errors:
                raise ValueError(
                    f"[{self.model_name}] Data failed schema contract: {errors[:5]}"
                )
            return data

        raise TypeError(
            f"[{self.model_name}] Unsupported tabular input type: {type(data).__name__}"
        )

    def validate_training_data(self, records: TabularInput) -> None:
        errors = (
            self.spec.validate_dataframe(records, require_target=True)
            if hasattr(records, "columns")
            else self.spec.validate_records(records, require_target=True)
        )
        if errors:
            raise ValueError(
                f"[{self.model_name}] Training data failed schema contract: {errors[:5]}"
            )

    def validate_eval_data(self, records: TabularInput) -> None:
        errors = (
            self.spec.validate_dataframe(records, require_target=True)
            if hasattr(records, "columns")
            else self.spec.validate_records(records, require_target=True)
        )
        if errors:
            raise ValueError(
                f"[{self.model_name}] Eval data failed schema contract: {errors[:5]}"
            )

    @abstractmethod
    def fit(
        self,
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        """Fit model and return evaluation metrics dictionary."""

    @abstractmethod
    def save_artifact(self, output_dir: str | Path) -> Path:
        """Persist trained model artifact for MLflow / Repo 2 consumption."""
