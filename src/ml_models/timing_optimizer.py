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
        self.model = None
        self.feature_cols = [f["name"] for f in self.spec.features]
        self.duration_col = self.spec.target["name"]  # hours_until_return
        self.event_col = "event_returned"

    def fit(
        self,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]],
        params_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        import pandas as pd
        from lifelines import CoxPHFitter

        self.validate_training_data(train_records)

        cols_needed = self.feature_cols + [self.duration_col, self.event_col]
        train_df = pd.DataFrame(train_records)[cols_needed]
        eval_df = pd.DataFrame(eval_records)[cols_needed]

        self.model = CoxPHFitter(
            penalizer=0.01,
            **(params_override or {}),
        )
        self.model.fit(
            train_df,
            duration_col=self.duration_col,
            event_col=self.event_col,
        )

        c_index = self.model.score(eval_df, scoring_method="concordance_index")

        return {"c_index": round(float(c_index), 6)}

    def save_artifact(self, output_dir: str | Path) -> Path:
        import pickle
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "timing_optimizer.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        meta_path = out / "timing_optimizer_meta.json"
        meta_path.write_text(json.dumps({
            "model_name": self.model_name,
            "feature_cols": self.feature_cols,
            "duration_col": self.duration_col,
            "event_col": self.event_col,
        }, indent=2), encoding="utf-8")
        return model_path
