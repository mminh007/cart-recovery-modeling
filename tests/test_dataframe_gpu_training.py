"""Task 2 tests: Zero-list[dict] DataFrame validation, GPU fallback & Hillstrom Qini gate."""

from __future__ import annotations

import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import duckdb
import pytest

from src.evaluation.ml_metrics import (
    QUALITY_GATES,
    check_all_quality_gates,
    compute_binary_auc_roc,
)
from src.ml_models.base import (
    BaseTabularTrainer,
    detect_xgboost_device,
    fit_with_gpu_fallback,
)
from src.utils.feature_schema import FeatureSchemaRegistry
from src.utils.storage import read_tabular_dataframe


# ---------------------------------------------------------------------------
# Minimal duck-typed Series / DataFrame doubles for pandas-free host testing
# ---------------------------------------------------------------------------
class _FakeStrAccessor:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def strip(self) -> "_FakeSeries":
        return _FakeSeries(
            [v.strip() if isinstance(v, str) else v for v in self._values],
            dtype="object",
        )


class _FakeSeries:
    def __init__(self, values: list[Any], dtype: str) -> None:
        self._values = list(values)
        self.dtype = dtype

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def isna(self) -> "_FakeSeries":
        return _FakeSeries(
            [v is None or (isinstance(v, float) and math.isnan(v)) for v in self._values],
            dtype="bool",
        )

    def dropna(self) -> "_FakeSeries":
        return _FakeSeries(
            [v for v in self._values if not (v is None or (isinstance(v, float) and math.isnan(v)))],
            dtype=self.dtype,
        )

    def astype(self, target_type: Any) -> "_FakeSeries":
        if target_type is str:
            return _FakeSeries(["" if v is None else str(v) for v in self._values], dtype="object")
        return _FakeSeries([target_type(v) for v in self._values], dtype=str(target_type))

    @property
    def str(self) -> _FakeStrAccessor:
        return _FakeStrAccessor(self._values)

    def any(self) -> bool:
        return any(bool(v) for v in self._values)

    def isin(self, allowed: list[Any]) -> "_FakeSeries":
        allowed_set = set(allowed)
        return _FakeSeries([v in allowed_set for v in self._values], dtype="bool")

    def __invert__(self) -> "_FakeSeries":
        return _FakeSeries([not bool(v) for v in self._values], dtype="bool")

    def __lt__(self, other: Any) -> "_FakeSeries":
        return _FakeSeries([v < other for v in self._values], dtype="bool")

    def __gt__(self, other: Any) -> "_FakeSeries":
        return _FakeSeries([v > other for v in self._values], dtype="bool")

    def __eq__(self, other: object) -> "_FakeSeries":  # type: ignore[override]
        return _FakeSeries([v == other for v in self._values], dtype="bool")

    def __ne__(self, other: object) -> "_FakeSeries":  # type: ignore[override]
        return _FakeSeries([v != other for v in self._values], dtype="bool")

    def __or__(self, other: "_FakeSeries") -> "_FakeSeries":
        return _FakeSeries([bool(a) or bool(b) for a, b in zip(self._values, other._values)], dtype="bool")

    def __and__(self, other: "_FakeSeries") -> "_FakeSeries":
        return _FakeSeries([bool(a) and bool(b) for a, b in zip(self._values, other._values)], dtype="bool")


class _FakeDataFrame:
    def __init__(self, data: dict[str, tuple[list[Any], str]]) -> None:
        self._cols = {k: _FakeSeries(vals, dtype) for k, (vals, dtype) in data.items()}
        self.columns = list(data.keys())

    def __len__(self) -> int:
        if not self._cols:
            return 0
        return len(next(iter(self._cols.values())))

    def __getitem__(self, key: str) -> _FakeSeries:
        return self._cols[key]


def _valid_intent_columns() -> dict[str, tuple[list[Any], str]]:
    return {
        "session_duration_sec": ([120.5, 45.0], "float64"),
        "session_views_count": ([5, 2], "int64"),
        "session_categories_count": ([2, 1], "int64"),
        "session_brands_count": ([2, 1], "int64"),
        "session_unique_products": ([3, 1], "int64"),
        "views_per_unique_product": ([1.67, 2.0], "float64"),
        "cart_items_count": ([1, 2], "int64"),
        "cart_total_value": ([299.99, 50.0], "float64"),
        "cart_avg_price": ([299.99, 25.0], "float64"),
        "cart_max_price": ([299.99, 30.0], "float64"),
        "is_electronics": ([1, 0], "int64"),
        "cart_price_vs_cat_median": ([1.15, 0.9], "float64"),
        "prior_sessions_count": ([3, 0], "int64"),
        "prior_views_count": ([12, 0], "int64"),
        "prior_purchases_count": ([1, 0], "int64"),
        "prior_total_spend": ([199.0, 0.0], "float64"),
        "prior_conversion_rate": ([0.33, 0.0], "float64"),
        "days_since_first_seen": ([10.0, 0.0], "float64"),
        "event_hour": ([21, 9], "int64"),
        "day_of_week": ([4, 1], "int64"),
        "is_weekend": ([0, 0], "int64"),
        "purchased_within_7d": ([1, 0], "int64"),
    }


# ---------------------------------------------------------------------------
# Always-passing unit tests (zero heavy ML deps required)
# ---------------------------------------------------------------------------
def test_real_hillstrom_scale_uplift_passes_qini_gate() -> None:
    metric_key, threshold, is_blocking = QUALITY_GATES["uplift_model"]
    assert metric_key == "qini_coefficient"
    assert threshold == 0.02
    assert is_blocking is True

    # Realistic Hillstrom scale: low raw AUUC (~0.006) but strong Qini (0.035) passes
    res = check_all_quality_gates(
        {"uplift_model": {"auuc": 0.006, "qini_coefficient": 0.035}},
        raise_on_blocking_failure=True,
    )
    assert res["all_blocking_passed"] is True
    assert res["models"]["uplift_model"]["metric"] == "qini_coefficient"
    assert res["models"]["uplift_model"]["passed"] is True

    # Below 0.02 Qini fails blocking gate
    with pytest.raises(RuntimeError, match="qini_coefficient"):
        check_all_quality_gates(
            {"uplift_model": {"auuc": 0.05, "qini_coefficient": 0.01}},
            raise_on_blocking_failure=True,
        )


def test_read_tabular_dataframe_duckdb_fallback_and_pandas_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parquet_path = tmp_path / "sample_zstd.parquet"
    con = duckdb.connect()
    try:
        con.execute(
            """
            COPY (
                SELECT 1 AS user_id, 10.5 AS score, 'email' AS channel
                UNION ALL
                SELECT 2 AS user_id, 20.0 AS score, 'sms' AS channel
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [str(parquet_path)],
        )
    finally:
        con.close()

    # 1. Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        read_tabular_dataframe(tmp_path / "does_not_exist.parquet")

    # 2. DuckDB fallback when pandas is absent, with column projection
    monkeypatch.setitem(sys.modules, "pandas", None)  # forces ImportError on import pandas
    rows = read_tabular_dataframe(parquet_path, columns=["user_id", "channel"])
    assert isinstance(rows, list)
    assert rows == [
        {"user_id": 1, "channel": "email"},
        {"user_id": 2, "channel": "sms"},
    ]

    # 3. Pandas fast path calls pd.read_parquet(source, columns=columns) directly
    captured: dict[str, Any] = {}
    sentinel_df = object()
    fake_pandas = types.ModuleType("pandas")

    def fake_read_parquet(path: Any, columns: list[str] | None = None) -> Any:
        captured["path"] = Path(path)
        captured["columns"] = columns
        return sentinel_df

    fake_pandas.read_parquet = fake_read_parquet  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)

    result = read_tabular_dataframe(parquet_path, columns=["user_id", "score"])
    assert result is sentinel_df
    assert captured["path"] == parquet_path
    assert captured["columns"] == ["user_id", "score"]


def test_validate_dataframe_catches_missing_null_bool_and_out_of_bounds() -> None:
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    intent_spec = registry.get("intent_classifier")

    # Empty DataFrame
    assert intent_spec.validate_dataframe(_FakeDataFrame({})) != []

    # Valid DataFrame passes cleanly
    valid_df = _FakeDataFrame(_valid_intent_columns())
    assert intent_spec.validate_dataframe(valid_df, require_target=True) == []

    # Missing target, null feature, bool-as-int, and out-of-bounds event_hour=99
    bad_cols = _valid_intent_columns()
    bad_cols.pop("purchased_within_7d")
    bad_cols["cart_total_value"] = ([100.0, None], "float64")
    bad_cols["is_electronics"] = ([True, False], "bool")
    bad_cols["event_hour"] = ([99, 5], "int64")

    errors = intent_spec.validate_dataframe(_FakeDataFrame(bad_cols), require_target=True)
    assert any("purchased_within_7d" in e for e in errors)
    assert any("cart_total_value" in e for e in errors)
    assert any("is_electronics" in e for e in errors)
    assert any("event_hour" in e for e in errors)

    # Treatment and duration checks
    uplift_spec = registry.get("uplift_model")
    uplift_cols: dict[str, tuple[list[Any], str]] = {
        "treatment": ([1, 2], "int64"),
        "conversion": ([1, 0], "int64"),
    }
    for feat in uplift_spec.features:
        uplift_cols[feat.name] = ([1, 1], "float64" if feat.dtype == "float" else "int64")
    uplift_errors = uplift_spec.validate_dataframe(_FakeDataFrame(uplift_cols), require_target=True)
    assert any("treatment" in e for e in uplift_errors)

    timing_spec = registry.get("timing_optimizer")
    timing_cols: dict[str, tuple[list[Any], str]] = {
        "hours_until_return": ([12.0, -5.0], "float64"),
        "event_returned": ([1, 0], "int64"),
    }
    for feat in timing_spec.features:
        timing_cols[feat.name] = ([1, 1], "float64" if feat.dtype == "float" else "int64")
    timing_errors = timing_spec.validate_dataframe(_FakeDataFrame(timing_cols), require_target=True)
    assert any("hours_until_return" in e for e in timing_errors)

    # BaseTabularTrainer.to_validated_dataframe works with duck-typed DataFrame
    class _CheckTrainer(BaseTabularTrainer):
        def fit(self, train_records: Any, eval_records: Any, params_override=None, extra_callbacks=None) -> dict[str, float]:
            return {}

        def save_artifact(self, output_dir: str | Path) -> Path:
            return Path(output_dir)

    trainer = _CheckTrainer("intent_classifier")
    assert trainer.to_validated_dataframe(valid_df) is valid_df
    with pytest.raises(ValueError, match="schema contract"):
        trainer.to_validated_dataframe(_FakeDataFrame(bad_cols))


def test_detect_xgboost_device_and_gpu_fallback_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicit disable via env
    monkeypatch.setenv("USE_GPU", "false")
    assert detect_xgboost_device() == "cpu"
    assert detect_xgboost_device("0") == "cpu"
    assert detect_xgboost_device("off") == "cpu"

    # Mock torch unavailable + nvidia-smi present -> cuda
    monkeypatch.setenv("USE_GPU", "auto")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr("shutil.which", lambda cmd: "C:/bin/nvidia-smi.exe" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="GPU 0: RTX 4090\n", stderr=""
        ),
    )
    assert detect_xgboost_device() == "cuda"

    # Mock nvidia-smi absent -> cpu
    monkeypatch.setattr("shutil.which", lambda cmd: None)
    assert detect_xgboost_device() == "cpu"

    # fit_with_gpu_fallback retries once on CPU with n_jobs=-1
    seen_params: list[dict[str, Any]] = []

    def flaky_fit(p: dict[str, Any]) -> str:
        seen_params.append(dict(p))
        if p.get("device") != "cpu":
            raise RuntimeError("No OpenCL device found")
        return "trained_on_cpu"

    result = fit_with_gpu_fallback(flaky_fit, {"device": "gpu", "n_estimators": 50})
    assert result == "trained_on_cpu"
    assert len(seen_params) == 2
    assert seen_params[0]["device"] == "gpu"
    assert seen_params[1]["device"] == "cpu"
    assert seen_params[1]["n_jobs"] == -1

    # Already on CPU -> re-raises immediately without retry
    cpu_calls = 0

    def broken_cpu_fit(p: dict[str, Any]) -> str:
        nonlocal cpu_calls
        cpu_calls += 1
        raise RuntimeError("real training error")

    with pytest.raises(RuntimeError, match="real training error"):
        fit_with_gpu_fallback(broken_cpu_fit, {"device": "cpu"})
    assert cpu_calls == 1


def test_compute_binary_auc_roc_exact_parity() -> None:
    assert compute_binary_auc_roc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_binary_auc_roc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert compute_binary_auc_roc([1, 1, 1], [0.2, 0.5, 0.9]) == 0.5
    assert compute_binary_auc_roc([0, 0, 0], [0.2, 0.5, 0.9]) == 0.5
    # Ties produce exact 0.5
    assert compute_binary_auc_roc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # Partial ordering with tie: pos(0.5) vs neg(0.5)=0.5, pos(0.5) vs neg(0.1)=1.0,
    # pos(0.9) vs neg(0.5)=1.0, pos(0.9) vs neg(0.1)=1.0 -> 3.5/4 = 0.875
    assert compute_binary_auc_roc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == 0.875

    with pytest.raises(ValueError):
        compute_binary_auc_roc([], [])
    with pytest.raises(ValueError):
        compute_binary_auc_roc([0, 1], [0.5])


# ---------------------------------------------------------------------------
# Schema-respecting synthetic row generator & Docker/vast.ai integration tests
# ---------------------------------------------------------------------------
def _build_valid_rows(
    spec: Any,
    n: int,
    target_fn: Any,
) -> list[dict[str, Any]]:
    """Build ``n`` synthetic rows strictly respecting every feature's dtype and bounds."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row: dict[str, Any] = {}
        frac = (i % 10) / 9.0
        for feat in spec.features:
            if feat.dtype == "int":
                lo = int(feat.min_value) if feat.min_value is not None else 0
                hi = int(feat.max_value) if feat.max_value is not None else lo + 9
                span = hi - lo + 1
                row[feat.name] = lo + (i % max(span, 1))
            elif feat.dtype == "float":
                lo = float(feat.min_value) if feat.min_value is not None else 0.0
                hi = float(feat.max_value) if feat.max_value is not None else lo + 10.0
                row[feat.name] = round(lo + frac * (hi - lo), 4)
            elif feat.dtype == "str":
                row[feat.name] = f"val_{i % 3}"
            else:
                row[feat.name] = 0
        row[spec.target.name] = target_fn(i)
        rows.append(row)
    return rows


def test_integration_row_generator_satisfies_feature_schemas() -> None:
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    for model_name in ("intent_classifier", "churn_predictor"):
        spec = registry.get(model_name)
        rows = _build_valid_rows(spec, 60, lambda i: 1 if i % 2 == 0 else 0)
        assert spec.validate_records(rows, require_target=True) == []


def test_intent_classifier_fits_on_duckdb_parquet_dataframe(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("lightgbm")

    from src.ml_models.intent_classifier import IntentClassifierTrainer

    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    spec = registry.get("intent_classifier")
    rows = _build_valid_rows(spec, 60, lambda i: 1 if i % 2 == 0 else 0)

    train_path = tmp_path / "intent_train.parquet"
    eval_path = tmp_path / "intent_eval.parquet"
    pd.DataFrame(rows[:40]).to_parquet(train_path, index=False)
    pd.DataFrame(rows[40:]).to_parquet(eval_path, index=False)

    train_df = read_tabular_dataframe(train_path)
    eval_df = read_tabular_dataframe(eval_path)
    trainer = IntentClassifierTrainer("configs/feature_schema.yaml")
    metrics = trainer.fit(train_df, eval_df, params_override={"n_estimators": 10})
    assert "auc_roc" in metrics


def test_churn_predictor_fits_on_duckdb_parquet_dataframe(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("xgboost")

    from src.ml_models.churn_predictor import ChurnPredictorTrainer

    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    spec = registry.get("churn_predictor")
    rows = _build_valid_rows(spec, 60, lambda i: 1 if i % 2 == 0 else 0)

    train_path = tmp_path / "churn_train.parquet"
    eval_path = tmp_path / "churn_eval.parquet"
    pd.DataFrame(rows[:40]).to_parquet(train_path, index=False)
    pd.DataFrame(rows[40:]).to_parquet(eval_path, index=False)

    train_df = read_tabular_dataframe(train_path)
    eval_df = read_tabular_dataframe(eval_path)
    trainer = ChurnPredictorTrainer("configs/feature_schema.yaml")
    metrics = trainer.fit(train_df, eval_df, params_override={"n_estimators": 10})
    assert "auc_roc" in metrics
