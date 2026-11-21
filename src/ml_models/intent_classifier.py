"""LightGBM-based Purchase Intent Classifier.

Predicts probability of purchase within 7 days after cart abandonment.
Uses configs/ml/intent_classifier.yaml for hyperparameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ml_models.base import BaseTabularTrainer


class IntentClassifierTrainer(BaseTabularTrainer):
    """LightGBM binary classifier for cart abandonment → purchase intent."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("intent_classifier", schema_path)
        self.model = None
        self.feature_cols = [f["name"] for f in self.spec.features]
        self.target_col = self.spec.target["name"]

    def fit(
        self,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]],
        params_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        import lightgbm as lgb
        import numpy as np

        self.validate_training_data(train_records)

        train_X = np.array([[r[c] for c in self.feature_cols] for r in train_records])
        train_y = np.array([r[self.target_col] for r in train_records])
        eval_X = np.array([[r[c] for c in self.feature_cols] for r in eval_records])
        eval_y = np.array([r[self.target_col] for r in eval_records])

        default_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "is_unbalance": True,
            "verbose": -1,
        }
        if params_override:
            default_params.update(params_override)

        early_stop = default_params.pop("early_stopping_rounds", 50)
        self.model = lgb.LGBMClassifier(**default_params)
        self.model.fit(
            train_X, train_y,
            eval_set=[(eval_X, eval_y)],
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )

        preds = self.model.predict_proba(eval_X)[:, 1]
        from sklearn.metrics import roc_auc_score, average_precision_score
        auc_roc = roc_auc_score(eval_y, preds)
        pr_auc = average_precision_score(eval_y, preds)

        return {"auc_roc": round(auc_roc, 6), "pr_auc": round(pr_auc, 6)}

    def save_artifact(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "intent_classifier.txt"
        self.model.booster_.save_model(str(model_path))
        
        meta_path = out / "intent_classifier_meta.json"
        meta_path.write_text(json.dumps({
            "model_name": self.model_name,
            "feature_cols": self.feature_cols,
            "target_col": self.target_col,
        }, indent=2), encoding="utf-8")
        return model_path
