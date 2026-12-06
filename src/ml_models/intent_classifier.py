"""LightGBM-based Purchase Intent Classifier.

Predicts calibrated probability of purchase within 7 days after cart abandonment.
Uses configs/ml/intent_classifier.yaml for default hyperparameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.evaluation.ml_metrics import compute_binary_auc_roc
from src.ml_models.base import BaseTabularTrainer


class IntentClassifierTrainer(BaseTabularTrainer):
    """LightGBM binary classifier for cart abandonment -> purchase intent."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("intent_classifier", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name

    @staticmethod
    def _compute_sliced_auc(
        eval_records: list[dict[str, Any]],
        eval_y: Sequence[int],
        preds: Sequence[float],
    ) -> dict[str, float]:
        """Compute domain-sliced ROC-AUC for electronics vs non-electronics segments."""
        sliced: dict[str, float] = {}
        for flag_val, metric_name in ((1, "auc_electronics"), (0, "auc_non_electronics")):
            sub_y = [
                int(y)
                for r, y in zip(eval_records, eval_y)
                if int(r.get("is_electronics", 0)) == flag_val
            ]
            sub_p = [
                float(p)
                for r, p in zip(eval_records, preds)
                if int(r.get("is_electronics", 0)) == flag_val
            ]
            if len(set(sub_y)) >= 2:
                sliced[metric_name] = compute_binary_auc_roc(sub_y, sub_p)
        return sliced

    def fit(
        self,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]],
        params_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        import lightgbm as lgb
        import numpy as np
        from sklearn.metrics import average_precision_score, brier_score_loss

        self.validate_training_data(train_records)
        self.validate_eval_data(eval_records)

        train_X = np.array([[r[c] for c in self.feature_cols] for r in train_records])
        train_y = np.array([r[self.target_col] for r in train_records])
        eval_X = np.array([[r[c] for c in self.feature_cols] for r in eval_records])
        eval_y = np.array([r[self.target_col] for r in eval_records])

        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "is_unbalance": False,
            "verbose": -1,
        }
        params.update(self.default_hyperparameters)
        if len(train_records) < 500:
            params["min_child_samples"] = min(
                int(params.get("min_child_samples", 20)),
                max(5, len(train_records) // 10),
            )
        if params_override:
            params.update(params_override)

        early_stop = params.pop("early_stopping_rounds", 50)
        self.model = lgb.LGBMClassifier(**params)
        self.model.fit(
            train_X,
            train_y,
            eval_set=[(eval_X, eval_y)],
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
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

        metrics: dict[str, float] = {
            "auc_roc": round(auc_roc, 6),
            "pr_auc": round(pr_auc, 6),
            "brier_score": round(brier, 6),
        }
        metrics.update(self._compute_sliced_auc(eval_records, y_list, p_list))
        return metrics

    def save_artifact(self, output_dir: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError(f"[{self.model_name}] Cannot save artifact before fit() is called.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "intent_classifier.txt"
        self.model.booster_.save_model(str(model_path))

        meta_path = out / "intent_classifier_meta.json"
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
