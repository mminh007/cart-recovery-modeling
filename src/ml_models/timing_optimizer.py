"""Lifelines CoxPH Survival model for optimal re-engagement timing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ml_models.base import BaseTabularTrainer


class TimingOptimizerTrainer(BaseTabularTrainer):
    """CoxPH survival model predicting optimal time to re-engage abandoned cart users."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("timing_optimizer", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.duration_col = self.spec.duration_col or "hours_until_return"
        self.event_col = self.spec.target.name

    def fit(
        self,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]],
        params_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        import pandas as pd
        from lifelines import CoxPHFitter

        self.validate_training_data(train_records)
        self.validate_eval_data(eval_records)

        cols_needed = self.feature_cols + [self.duration_col, self.event_col]
        train_df = pd.DataFrame(train_records)[cols_needed]
        eval_df = pd.DataFrame(eval_records)[cols_needed]

        cox_params: dict[str, Any] = {
            "penalizer": float(self.default_hyperparameters.get("penalizer", 0.01)),
            "l1_ratio": float(self.default_hyperparameters.get("l1_ratio", 0.0)),
        }
        if params_override:
            cox_params.update(params_override)

        self.model = CoxPHFitter(**cox_params)
        self.model.fit(
            train_df,
            duration_col=self.duration_col,
            event_col=self.event_col,
        )

        if int(eval_df[self.event_col].sum()) == 0:
            c_index = 0.5
        else:
            c_index = float(self.model.score(eval_df, scoring_method="concordance_index"))

        return {"c_index": round(c_index, 6)}

    def save_artifact(self, output_dir: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError(f"[{self.model_name}] Cannot save artifact before fit() is called.")
        import pickle

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "timing_optimizer.pkl"
        with model_path.open("wb") as f:
            pickle.dump(self.model, f)
        meta_path = out / "timing_optimizer_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "feature_cols": self.feature_cols,
                    "duration_col": self.duration_col,
                    "event_col": self.event_col,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
