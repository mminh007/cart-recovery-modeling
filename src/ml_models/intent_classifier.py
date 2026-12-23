"""LightGBM-based Purchase Intent Classifier.

Predicts calibrated probability of purchase within 7 days after cart abandonment.
Uses configs/ml/intent_classifier.yaml for default hyperparameters.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from src.evaluation.ml_metrics import compute_binary_auc_roc
from src.ml_models.base import BaseTabularTrainer, TabularInput, fit_with_gpu_fallback


class IntentClassifierTrainer(BaseTabularTrainer):
    """LightGBM binary classifier for cart abandonment -> purchase intent."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("intent_classifier", schema_path)
        self.model: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name

    @staticmethod
    def _compute_sliced_auc(
        eval_records: TabularInput,
        eval_y: Sequence[int] | Any,
        preds: Sequence[float] | Any,
    ) -> dict[str, float]:
        """Compute domain-sliced ROC-AUC for electronics vs non-electronics segments."""
        sliced: dict[str, float] = {}
        if hasattr(eval_records, "columns"):
            if "is_electronics" not in eval_records.columns:
                return sliced
            try:
                import numpy as np  # type: ignore[import-untyped]

                flags = eval_records["is_electronics"].to_numpy(dtype=np.int8, copy=False)
                y_arr = np.asarray(eval_y, dtype=np.int64)
                p_arr = np.asarray(preds, dtype=np.float64)
                for flag_val, metric_name in ((1, "auc_electronics"), (0, "auc_non_electronics")):
                    mask = flags == flag_val
                    if np.any(mask) and np.unique(y_arr[mask]).size >= 2:
                        sliced[metric_name] = compute_binary_auc_roc(y_arr[mask], p_arr[mask])
                return sliced
            except ImportError:
                flags_list = [int(v) for v in eval_records["is_electronics"]]
                y_seq = list(eval_y)
                p_seq = list(preds)
                for flag_val, metric_name in ((1, "auc_electronics"), (0, "auc_non_electronics")):
                    sub_y = [int(y) for f, y in zip(flags_list, y_seq) if f == flag_val]
                    sub_p = [float(p) for f, p in zip(flags_list, p_seq) if f == flag_val]
                    if len(set(sub_y)) >= 2:
                        sliced[metric_name] = compute_binary_auc_roc(sub_y, sub_p)
                return sliced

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
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        import lightgbm as lgb
        import numpy as np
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

        lgb_device = "gpu" if os.getenv("LIGHTGBM_DEVICE", "cpu").strip().lower() == "gpu" else "cpu"
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "is_unbalance": False,
            "n_jobs": -1,
            "device": lgb_device,
            "verbose": -1,
        }
        params.update(self.default_hyperparameters)
        if len(train_df) < 500:
            params["min_child_samples"] = min(
                int(params.get("min_child_samples", 20)),
                max(5, len(train_df) // 10),
            )
        if params_override:
            params.update(params_override)

        early_stop = params.pop("early_stopping_rounds", 50)
        callbacks: list[Any] = [lgb.early_stopping(early_stop, verbose=False)]
        if extra_callbacks:
            callbacks.extend(extra_callbacks)

        def _fit_lgb(fit_params: dict[str, Any]) -> Any:
            model = lgb.LGBMClassifier(**fit_params)
            model.fit(
                train_X,
                train_y,
                eval_set=[(eval_X, eval_y)],
                callbacks=list(callbacks),
            )
            return model

        self.model = fit_with_gpu_fallback(
            _fit_lgb,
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

        metrics: dict[str, float] = {
            "auc_roc": round(auc_roc, 6),
            "pr_auc": round(pr_auc, 6),
            "brier_score": round(brier, 6),
        }
        metrics.update(self._compute_sliced_auc(eval_df, eval_y, preds))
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
