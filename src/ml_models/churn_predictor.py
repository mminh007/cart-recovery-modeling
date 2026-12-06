"""XGBoost-based Churn Predictor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.evaluation.ml_metrics import compute_binary_auc_roc
from src.ml_models.base import BaseTabularTrainer


class ChurnPredictorTrainer(BaseTabularTrainer):
    """XGBoost binary classifier for churn prediction with calibrated probabilities."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("churn_predictor", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name

    def fit(
        self,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]],
        params_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        import numpy as np
        import xgboost as xgb
        from sklearn.metrics import average_precision_score, brier_score_loss

        self.validate_training_data(train_records)
        self.validate_eval_data(eval_records)

        train_X = np.array([[r[c] for c in self.feature_cols] for r in train_records])
        train_y = np.array([r[self.target_col] for r in train_records])
        eval_X = np.array([[r[c] for c in self.feature_cols] for r in eval_records])
        eval_y = np.array([r[self.target_col] for r in eval_records])

        params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "early_stopping_rounds": 50,
            "scale_pos_weight": 1.0,
            "tree_method": "hist",
            "verbosity": 0,
        }
        params.update(self.default_hyperparameters)
        if params_override:
            params.update(params_override)

        self.model = xgb.XGBClassifier(**params)
        self.model.fit(
            train_X,
            train_y,
            eval_set=[(eval_X, eval_y)],
            verbose=False,
        )

        preds = self.model.predict_proba(eval_X)[:, 1]
        y_list = [int(v) for v in eval_y]
        p_list = [float(v) for v in preds]
        auc_roc = compute_binary_auc_roc(y_list, p_list)
        pr_auc = (
            float(average_precision_score(eval_y, preds))
            if len(set(y_list)) >= 2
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
