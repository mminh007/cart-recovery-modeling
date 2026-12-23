"""LightGBM Multiclass Channel Selector for optimal outreach channel prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.ml_models.base import BaseTabularTrainer, TabularInput, fit_with_gpu_fallback


class ChannelSelectorTrainer(BaseTabularTrainer):
    """LightGBM multiclass classifier selecting optimal outreach channel (email/sms/push/zalo)."""

    CHANNEL_LABELS = ["email", "push", "sms", "zalo"]

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("channel_selector", schema_path)
        self.model: Any = None
        self.label_encoder: Any = None
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name

    def fit(
        self,
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        import lightgbm as lgb
        import numpy as np
        from sklearn.metrics import classification_report
        from sklearn.preprocessing import LabelEncoder

        train_df = self.to_validated_dataframe(train_records, require_target=True)
        eval_df = self.to_validated_dataframe(eval_records, require_target=True)

        if hasattr(train_df, "columns"):
            train_labels = train_df[self.target_col].astype(str).tolist()
        else:
            train_labels = [str(r[self.target_col]) for r in train_df]

        if hasattr(eval_df, "columns"):
            eval_labels = eval_df[self.target_col].astype(str).tolist()
        else:
            eval_labels = [str(r[self.target_col]) for r in eval_df]

        observed_classes = sorted(set(train_labels) | set(eval_labels))
        if len(observed_classes) < 2:
            raise ValueError(
                f"[{self.model_name}] Need at least 2 channel classes to train, got {observed_classes}"
            )

        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(observed_classes)
        n_classes = len(self.label_encoder.classes_)

        if hasattr(train_df, "columns"):
            train_X = train_df[self.feature_cols].to_numpy(dtype=np.float32, copy=False)
        else:
            train_X = np.array(
                [[r[c] for c in self.feature_cols] for r in train_df], dtype=np.float32
            )
        train_y = self.label_encoder.transform(train_labels)

        if hasattr(eval_df, "columns"):
            eval_X = eval_df[self.feature_cols].to_numpy(dtype=np.float32, copy=False)
        else:
            eval_X = np.array(
                [[r[c] for c in self.feature_cols] for r in eval_df], dtype=np.float32
            )
        eval_y = self.label_encoder.transform(eval_labels)

        lgb_device = "gpu" if os.getenv("LIGHTGBM_DEVICE", "cpu").strip().lower() == "gpu" else "cpu"
        params: dict[str, Any] = {
            "objective": "multiclass" if n_classes > 2 else "binary",
            "metric": "multi_logloss" if n_classes > 2 else "binary_logloss",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "n_estimators": 300,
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
        if n_classes > 2:
            params["num_class"] = n_classes
        else:
            params["objective"] = "binary"
            params.pop("num_class", None)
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

        preds = self.model.predict(eval_X)
        accuracy = float(np.mean(preds == eval_y))

        report = classification_report(
            eval_y,
            preds,
            labels=list(range(n_classes)),
            target_names=list(self.label_encoder.classes_),
            output_dict=True,
            zero_division=0,
        )
        macro_f1 = float(report["macro avg"]["f1-score"])

        return {"accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6)}

    def save_artifact(self, output_dir: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError(f"[{self.model_name}] Cannot save artifact before fit() is called.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "channel_selector.txt"
        self.model.booster_.save_model(str(model_path))

        classes = (
            list(self.label_encoder.classes_)
            if self.label_encoder is not None
            else list(self.CHANNEL_LABELS)
        )
        meta_path = out / "channel_selector_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "feature_cols": self.feature_cols,
                    "target_col": self.target_col,
                    "channel_labels": classes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
