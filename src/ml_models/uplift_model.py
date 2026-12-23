"""CausalML X-Learner based Uplift Model for treatment effect estimation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.ml_models.base import BaseTabularTrainer, TabularInput


class _ConstantProbabilityModel:
    """Picklable fallback predictor when a treatment/control arm has only a single target class."""

    def __init__(self, positive_prob: float) -> None:
        self.positive_prob = float(positive_prob)

    def predict_proba(self, X: Any) -> Any:
        import numpy as np

        n = len(X)
        p1 = np.full(n, self.positive_prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class UpliftModelTrainer(BaseTabularTrainer):
    """X-Learner uplift model estimating incremental conversion lift from email treatment."""

    def __init__(self, schema_path: str | Path = "configs/feature_schema.yaml") -> None:
        super().__init__("uplift_model", schema_path)
        self.model: Any = None
        self.model_variant: str = "unfitted"
        self.feature_cols = list(self.spec.feature_names)
        self.target_col = self.spec.target.name
        self.treatment_col = self.spec.treatment_col or "treatment"

    def fit(
        self,
        train_records: TabularInput,
        eval_records: TabularInput,
        params_override: dict[str, Any] | None = None,
        extra_callbacks: list[Any] | None = None,
    ) -> dict[str, float]:
        import numpy as np

        train_df = self.to_validated_dataframe(train_records, require_target=True)
        eval_df = self.to_validated_dataframe(eval_records, require_target=True)

        if hasattr(train_df, "columns"):
            train_X = train_df[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
            train_y = train_df[self.target_col].to_numpy(dtype=np.int32, copy=False)
            train_t = train_df[self.treatment_col].to_numpy(dtype=np.int32, copy=False)
        else:
            train_X = np.array(
                [[r[c] for c in self.feature_cols] for r in train_df], dtype=np.float64
            )
            train_y = np.array([r[self.target_col] for r in train_df], dtype=np.int32)
            train_t = np.array([r[self.treatment_col] for r in train_df], dtype=np.int32)

        if hasattr(eval_df, "columns"):
            eval_X = eval_df[self.feature_cols].to_numpy(dtype=np.float64, copy=False)
            eval_y = eval_df[self.target_col].to_numpy(dtype=np.int32, copy=False)
            eval_t = eval_df[self.treatment_col].to_numpy(dtype=np.int32, copy=False)
        else:
            eval_X = np.array(
                [[r[c] for c in self.feature_cols] for r in eval_df], dtype=np.float64
            )
            eval_y = np.array([r[self.target_col] for r in eval_df], dtype=np.int32)
            eval_t = np.array([r[self.treatment_col] for r in eval_df], dtype=np.int32)

        merged_cfg = dict(self.default_hyperparameters)
        if params_override:
            merged_cfg.update(params_override)

        gb_params = {
            "n_estimators": int(merged_cfg.get("n_estimators", 200)),
            "max_depth": int(merged_cfg.get("max_depth", 4)),
            "learning_rate": float(merged_cfg.get("learning_rate", 0.05)),
            "random_state": int(merged_cfg.get("random_state", 42)),
        }

        try:
            from causalml.inference.meta import BaseXClassifier
            from sklearn.ensemble import GradientBoostingClassifier

            learner = GradientBoostingClassifier(**gb_params)
            self.model = BaseXClassifier(learner=learner)
            self.model.fit(X=train_X, treatment=train_t, y=train_y)
            self.model_variant = "causalml_x_learner"
            tau_eval = self.model.predict(X=eval_X).flatten()
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier

            def _fit_arm(X_arm: Any, y_arm: Any) -> Any:
                unique = np.unique(y_arm)
                if unique.size < 2:
                    prob = float(y_arm.mean()) if len(y_arm) > 0 else 0.0
                    return _ConstantProbabilityModel(prob)
                clf = GradientBoostingClassifier(**gb_params)
                clf.fit(X_arm, y_arm)
                return clf

            mask_t = train_t == 1
            mask_c = train_t == 0
            model_t = _fit_arm(train_X[mask_t], train_y[mask_t])
            model_c = _fit_arm(train_X[mask_c], train_y[mask_c])

            self.model = {"treatment": model_t, "control": model_c}
            self.model_variant = "sklearn_t_learner_fallback"
            tau_eval = model_t.predict_proba(eval_X)[:, 1] - model_c.predict_proba(eval_X)[:, 1]

        auuc = self._compute_auuc(tau_eval, eval_y, eval_t)
        qini = self._compute_qini(tau_eval, eval_y, eval_t)

        return {"auuc": round(auuc, 6), "qini_coefficient": round(qini, 6)}

    @staticmethod
    def _compute_auuc(tau: Sequence[float] | Any, y: Sequence[float] | Any, t: Sequence[int] | Any) -> float:
        """Compute Area Under Uplift Curve (vectorized via NumPy when available, zero-dep fallback)."""
        try:
            import numpy as np  # type: ignore[import-untyped]

            tau_arr = np.asarray(tau, dtype=np.float64)
            if tau_arr.size == 0:
                return 0.0
            y_arr = np.asarray(y, dtype=np.float64)
            t_arr = np.asarray(t, dtype=np.int64)
            order = np.argsort(-tau_arr, kind="mergesort")
            y_s = y_arr[order]
            t_s = t_arr[order]
            is_t = (t_s == 1).astype(np.float64)
            is_c = 1.0 - is_t
            cum_n_t = np.cumsum(is_t)
            cum_n_c = np.cumsum(is_c)
            cum_y_t = np.cumsum(y_s * is_t)
            cum_y_c = np.cumsum(y_s * is_c)
            lift = (cum_y_t / np.maximum(cum_n_t, 1.0)) - (cum_y_c / np.maximum(cum_n_c, 1.0))
            return float(np.mean(lift))
        except ImportError:
            pass

        pairs = sorted(
            zip(
                (float(v) for v in tau),
                (float(v) for v in y),
                (int(v) for v in t),
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        if not pairs:
            return 0.0

        n_t = 0
        n_c = 0
        y_t = 0.0
        y_c = 0.0
        auuc_values: list[float] = []
        for _, yi, ti in pairs:
            if ti == 1:
                n_t += 1
                y_t += yi
            else:
                n_c += 1
                y_c += yi
            lift = (y_t / max(n_t, 1)) - (y_c / max(n_c, 1))
            auuc_values.append(lift)
        return float(sum(auuc_values) / len(auuc_values))

    @staticmethod
    def _compute_qini(tau: Sequence[float] | Any, y: Sequence[float] | Any, t: Sequence[int] | Any) -> float:
        """Compute scale-invariant normalized Qini coefficient above random targeting."""
        try:
            import numpy as np  # type: ignore[import-untyped]

            tau_arr = np.asarray(tau, dtype=np.float64)
            n = int(tau_arr.size)
            if n == 0:
                return 0.0
            y_arr = np.asarray(y, dtype=np.float64)
            t_arr = np.asarray(t, dtype=np.int64)
            order = np.argsort(-tau_arr, kind="mergesort")
            y_s = y_arr[order]
            t_s = t_arr[order]
            is_t = (t_s == 1).astype(np.float64)
            n_t_total = float(is_t.sum())
            if n_t_total == 0.0:
                return 0.0
            is_c = 1.0 - is_t
            cum_n_t = np.cumsum(is_t)
            cum_n_c = np.cumsum(is_c)
            cum_y_t = np.cumsum(y_s * is_t)
            cum_y_c = np.cumsum(y_s * is_c)
            q_vals = cum_y_t - cum_y_c * (cum_n_t / np.maximum(cum_n_c, 1.0))
            qini_curve = np.concatenate(([0.0], q_vals))
            area_model = float(np.sum(0.5 * (qini_curve[:-1] + qini_curve[1:])))
            area_random = 0.5 * n * float(qini_curve[-1])
            return float((area_model - area_random) / (n * n_t_total))
        except ImportError:
            pass

        pairs = sorted(
            zip(
                (float(v) for v in tau),
                (float(v) for v in y),
                (int(v) for v in t),
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        n = len(pairs)
        if n == 0:
            return 0.0

        n_t_total = sum(1 for _, _, ti in pairs if ti == 1)
        if n_t_total == 0:
            return 0.0

        cum_y_t = 0.0
        cum_y_c = 0.0
        cum_n_t = 0
        cum_n_c = 0
        qini_curve: list[float] = [0.0]
        for _, yi, ti in pairs:
            if ti == 1:
                cum_n_t += 1
                cum_y_t += yi
            else:
                cum_n_c += 1
                cum_y_c += yi
            q = cum_y_t - cum_y_c * (cum_n_t / max(cum_n_c, 1))
            qini_curve.append(q)

        # Excess area above random targeting line normalized by n * n_t_total (scale-invariant)
        area_model = sum(
            0.5 * (qini_curve[i] + qini_curve[i + 1]) for i in range(len(qini_curve) - 1)
        )
        area_random = 0.5 * n * qini_curve[-1]
        return float((area_model - area_random) / (n * n_t_total))

    def save_artifact(self, output_dir: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError(f"[{self.model_name}] Cannot save artifact before fit() is called.")
        import pickle

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "uplift_model.pkl"
        with model_path.open("wb") as f:
            pickle.dump(self.model, f)
        meta_path = out / "uplift_model_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "model_variant": self.model_variant,
                    "feature_cols": self.feature_cols,
                    "target_col": self.target_col,
                    "treatment_col": self.treatment_col,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return model_path
