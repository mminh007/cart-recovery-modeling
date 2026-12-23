"""Weights & Biases (W&B) experiment tracking wrapper with graceful offline no-op."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)


class WandbRunContext:
    """Context manager wrapping a W&B run that degrades cleanly when unconfigured.

    Activates only when ``enabled=True`` AND either ``WANDB_API_KEY`` is set or
    ``WANDB_MODE=offline``. If ``WANDB_MODE=disabled`` or ``wandb`` is not installed
    or fails to initialize, ``.active`` remains ``False`` and all methods are no-ops.
    """

    def __init__(
        self,
        run_name: str,
        job_type: str,
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.run_name = run_name
        self.job_type = job_type
        self.config = config
        self.tags = tags
        self.group = group
        self.enabled = enabled

        self.active: bool = False
        self.run_id: str | None = None
        self.run_url: str | None = None
        self._wandb: Any = None
        self._run: Any = None

    def _has_credentials_or_offline(self) -> bool:
        mode = os.getenv("WANDB_MODE", "").strip().lower()
        if mode == "disabled":
            return False
        has_key = bool(os.getenv("WANDB_API_KEY", "").strip())
        return has_key or mode == "offline"

    def __enter__(self) -> WandbRunContext:
        if not self.enabled or not self._has_credentials_or_offline():
            return self

        try:
            import wandb  # type: ignore[import-not-found]

            run = wandb.init(
                project=os.getenv("WANDB_PROJECT", "cart-abandonment-ai"),
                entity=os.getenv("WANDB_ENTITY") or None,
                name=self.run_name,
                job_type=self.job_type,
                group=self.group,
                tags=self.tags,
                config=self.config,
                reinit=True,
            )
            if run is not None:
                self._wandb = wandb
                self._run = run
                self.active = True
                raw_id = getattr(run, "id", None)
                raw_url = getattr(run, "url", None)
                self.run_id = str(raw_id) if raw_id is not None else None
                self.run_url = str(raw_url) if raw_url is not None else None
        except Exception as exc:
            logger.warning(
                "W&B initialization failed for run '%s'; continuing without W&B tracking: %s",
                self.run_name,
                exc,
            )
            self.active = False
            self._wandb = None
            self._run = None
            self.run_id = None
            self.run_url = None

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        run = self._run
        self._run = None
        self.active = False
        if run is not None:
            try:
                run.finish()
            except Exception as exc:
                logger.warning("W&B run.finish() failed for '%s': %s", self.run_name, exc)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        """Log finite numeric metrics to the active W&B run (no-op when inactive)."""
        if not self.active or self._run is None:
            return
        clean = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(float(v))
        }
        if not clean:
            return
        try:
            self._run.log(clean)
        except Exception as exc:
            logger.warning("W&B log_metrics failed for '%s': %s", self.run_name, exc)

    def get_lightgbm_callbacks(self) -> list[Any]:
        """Return LightGBM W&B callback list when active, else empty list."""
        if not self.active:
            return []
        try:
            from wandb.integration.lightgbm import wandb_callback  # type: ignore[import-not-found]

            return [wandb_callback()]
        except Exception as exc:
            logger.warning("Failed to load W&B LightGBM callback: %s", exc)
            return []

    def get_xgboost_callbacks(self) -> list[Any]:
        """Return XGBoost W&B callback list when active, else empty list."""
        if not self.active:
            return []
        try:
            from wandb.integration.xgboost import WandbCallback  # type: ignore[import-not-found]

            return [WandbCallback(log_model=False)]
        except Exception as exc:
            logger.warning("Failed to load W&B XGBoost callback: %s", exc)
            return []
