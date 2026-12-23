"""Lifelines CoxPH Survival model for optimal re-engagement timing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.ml_models.base import BaseTabularTrainer, TabularInput


class TimingOptimizerTrainer(BaseTabularTrainer):
    """CoxPH survival model predicting optimal time to re-engage abandoned cart users."""

    TRANSFORMED_FEATURE_COLS = [
        "log_cart_total_value",
        "log_prior_sessions_count",
        "abandon_hour_sin",
        "abandon_hour_cos",
        "pref_hour_sin",
        "pref_hour_cos",
        "abandon_dow_sin",
        "abandon_dow_cos",
        "is_weekend",
    ]

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("timing_optimizer", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.duration_col = self.spec.duration_col or "hours_until_return"
        self.event_col = self.spec.target.name

    def _transform_covariates_records(
        self,
        records: list[dict[str, Any]],
        include_survival_targets: bool = True,
    ) -> list[dict[str, float]]:
        """Apply log1p stabilization and cyclic sin/cos encoding for linear CoxPH hazards."""
        transformed: list[dict[str, float]] = []
        two_pi = 2.0 * math.pi
        for r in records:
            ab_hr = float(r["abandon_hour"])
            pref_hr = float(r["preferred_active_hour"])
            ab_dow = float(r["abandon_day_of_week"])
            row: dict[str, float] = {
                "log_cart_total_value": math.log1p(max(0.0, float(r["cart_total_value"]))),
                "log_prior_sessions_count": math.log1p(max(0.0, float(r["prior_sessions_count"]))),
                "abandon_hour_sin": math.sin(two_pi * ab_hr / 24.0),
                "abandon_hour_cos": math.cos(two_pi * ab_hr / 24.0),
                "pref_hour_sin": math.sin(two_pi * pref_hr / 24.0),
                "pref_hour_cos": math.cos(two_pi * pref_hr / 24.0),
                "abandon_dow_sin": math.sin(two_pi * ab_dow / 7.0),
                "abandon_dow_cos": math.cos(two_pi * ab_dow / 7.0),
                "is_weekend": float(r["is_weekend"]),
            }
            if include_survival_targets:
                row[self.duration_col] = float(r[self.duration_col])
                row[self.event_col] = float(r[self.event_col])
            transformed.append(row)
        return transformed

    def _transform_covariates_dataframe(
        self,
        df: Any,
        include_survival_targets: bool = True,
    ) -> Any:
        """Vectorized NumPy log1p stabilization and cyclic sin/cos encoding for DataFrames."""
        import numpy as np
        import pandas as pd  # type: ignore[import-untyped]

        two_pi = 2.0 * np.pi
        ab_hr = df["abandon_hour"].to_numpy(dtype=np.float64, copy=False)
        pref_hr = df["preferred_active_hour"].to_numpy(dtype=np.float64, copy=False)
        ab_dow = df["abandon_day_of_week"].to_numpy(dtype=np.float64, copy=False)
        cart_val = df["cart_total_value"].to_numpy(dtype=np.float64, copy=False)
        prior_sess = df["prior_sessions_count"].to_numpy(dtype=np.float64, copy=False)

        data: dict[str, Any] = {
            "log_cart_total_value": np.log1p(np.maximum(0.0, cart_val)),
            "log_prior_sessions_count": np.log1p(np.maximum(0.0, prior_sess)),
            "abandon_hour_sin": np.sin(two_pi * ab_hr / 24.0),
            "abandon_hour_cos": np.cos(two_pi * ab_hr / 24.0),
            "pref_hour_sin": np.sin(two_pi * pref_hr / 24.0),
            "pref_hour_cos": np.cos(two_pi * pref_hr / 24.0),
            "abandon_dow_sin": np.sin(two_pi * ab_dow / 7.0),
            "abandon_dow_cos": np.cos(two_pi * ab_dow / 7.0),
            "is_weekend": df["is_weekend"].to_numpy(dtype=np.float64, copy=False),
        }
        if include_survival_targets:
            data[self.duration_col] = df[self.duration_col].to_numpy(dtype=np.float64, copy=False)
            data[self.event_col] = df[self.event_col].to_numpy(dtype=np.float64, copy=False)
        return pd.DataFrame(data)

    def fit(
        self,
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        import pandas as pd
        from lifelines import CoxPHFitter

        train_in = self.to_validated_dataframe(train_records, require_target=True)
        eval_in = self.to_validated_dataframe(eval_records, require_target=True)

        cols_needed = list(self.TRANSFORMED_FEATURE_COLS) + [self.duration_col, self.event_col]
        if hasattr(train_in, "columns"):
            train_df = self._transform_covariates_dataframe(train_in, include_survival_targets=True)[cols_needed]
        else:
            train_df = pd.DataFrame(
                self._transform_covariates_records(train_in, include_survival_targets=True)
            )[cols_needed]

        if hasattr(eval_in, "columns"):
            eval_df = self._transform_covariates_dataframe(eval_in, include_survival_targets=True)[cols_needed]
        else:
            eval_df = pd.DataFrame(
                self._transform_covariates_records(eval_in, include_survival_targets=True)
            )[cols_needed]

        if int(train_df[self.event_col].sum()) == 0:
            raise ValueError(
                f"[{self.model_name}] Training split contains 0 uncensored return events."
            )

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
                    "transformed_feature_cols": self.TRANSFORMED_FEATURE_COLS,
                    "duration_col": self.duration_col,
                    "event_col": self.event_col,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
