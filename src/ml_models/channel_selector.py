"""LightGBM Multiclass Channel Selector for optimal outreach channel prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ml_models.base import BaseTabularTrainer


class ChannelSelectorTrainer(BaseTabularTrainer):
    """LightGBM multiclass classifier selecting optimal outreach channel (email/sms/push/zalo)."""

    CHANNEL_LABELS = ["email", "push", "sms", "zalo"]

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("channel_selector", schema_path)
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
        from sklearn.preprocessing import LabelEncoder

        self.validate_training_data(train_records)

        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.CHANNEL_LABELS)

        train_X = np.array([[r[c] for c in self.feature_cols] for r in train_records])
        train_y = self.label_encoder.transform([r[self.target_col] for r in train_records])
        eval_X = np.array([[r[c] for c in self.feature_cols] for r in eval_records])
        eval_y = self.label_encoder.transform([r[self.target_col] for r in eval_records])

        default_params = {
            "objective": "multiclass",
            "num_class": len(self.CHANNEL_LABELS),
            "metric": "multi_logloss",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "n_estimators": 300,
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

        preds = self.model.predict(eval_X)
        accuracy = float(np.mean(preds == eval_y))

        from sklearn.metrics import classification_report
        report = classification_report(
            eval_y, preds,
            target_names=self.label_encoder.classes_,
            output_dict=True,
        )
        macro_f1 = report["macro avg"]["f1-score"]

        return {"accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6)}

    def save_artifact(self, output_dir: str | Path) -> Path:
        import pickle
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "channel_selector.txt"
        self.model.booster_.save_model(str(model_path))
        
        meta_path = out / "channel_selector_meta.json"
        meta_path.write_text(json.dumps({
            "model_name": self.model_name,
            "feature_cols": self.feature_cols,
            "target_col": self.target_col,
            "channel_labels": self.CHANNEL_LABELS,
        }, indent=2), encoding="utf-8")
        return model_path
