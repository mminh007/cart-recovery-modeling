"""XGBoost-based Churn Predictor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.evaluation.ml_metrics import compute_binary_auc_roc
from src.ml_models.base import (
    BaseTabularTrainer,
    TabularInput,
    detect_xgboost_device,
    fit_with_gpu_fallback,
)


class ChurnPredictorTrainer(BaseTabularTrainer):
    """XGBoost binary classifier for churn prediction with calibrated probabilities."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("churn_predictor", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name

    def fit(
        self,
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        import numpy as np
        import xgboost as xgb
        from sklearn.metrics import average_precision_score, brier_score_loss

        train_df = self.to_validated_dataframe(train_records, require_target=True)
        eval_df = self.to_validated_dataframe(eval_records, require_target=True)

        if hasattr(train_df, "columns"):
            train_X = train_df[self.feature_cols].to_numpy(dtype=np.float32, copy=False)
            train_y = train_df[self.target_col].to_numpy(dtype=np.int32, copy=False)
        else:
            train_X = np.array(
                [[r[c] for c in self.feature_cols] for r in train_df], dtype=np.float32
            )
            train_y = np.array([r[self.target_col] for r in train_df], dtype=np.int32)

        if hasattr(eval_df, "columns"):
            eval_X = eval_df[self.feature_cols].to_numpy(dtype=np.float32, copy=False)
            eval_y = eval_df[self.target_col].to_numpy(dtype=np.int32, copy=False)
        else:
            eval_X = np.array(
                [[r[c] for c in self.feature_cols] for r in eval_df], dtype=np.float32
            )
            eval_y = np.array([r[self.target_col] for r in eval_df], dtype=np.int32)

        params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "early_stopping_rounds": 50,
            "scale_pos_weight": 1.0,
            "tree_method": "hist",
            "device": detect_xgboost_device(),
            "n_jobs": -1,
            "verbosity": 0,
        }
        params.update(self.default_hyperparameters)
        if params_override:
            params.update(params_override)

        def _fit_xgb(fit_params: dict[str, Any]) -> Any:
            if extra_callbacks:
                fit_params["callbacks"] = list(extra_callbacks)
            model = xgb.XGBClassifier(**fit_params)
            model.fit(
                train_X,
                train_y,
                eval_set=[(eval_X, eval_y)],
                verbose=False,
            )
            return model

        self.model = fit_with_gpu_fallback(
            _fit_xgb,
            params,
            gpu_device_key="device",
            cpu_device_value="cpu",
        )

        preds = self.model.predict_proba(eval_X)[:, 1]
        auc_roc = compute_binary_auc_roc(eval_y, preds)
        pr_auc = (
            float(average_precision_score(eval_y, preds))
            if np.unique(eval_y).size >= 2
            else float(np.mean(eval_y))
        )
        brier = float(brier_score_loss(eval_y, preds))

        return {
            "auc_roc": round(auc_roc, 6),
            "pr_auc": round(pr_auc, 6),
            "brier_score": round(brier, 6),
        }

    def save_artifact(self, output_dir: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError(f"[{self.model_name}] Cannot save artifact before fit() is called.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "churn_predictor.json"
        self.model.save_model(str(model_path))

        meta_path = out / "churn_predictor_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "feature_cols": self.feature_cols,
                    "target_col": self.target_col,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
