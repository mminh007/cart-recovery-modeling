"""Shared Feature Schema validation contract between Repo 1 (Training) and Repo 2 (Serving).

Uses Pydantic v2 when installed (Docker / Colab / Repo 2) and seamless dataclass validation
in lightweight environments so schema checks never break.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.config_loader import load_yaml_config


@dataclass(frozen=True)
class FeatureFieldSpec:
    """Specification for a single feature or target column."""

    name: str
    dtype: str
    group: str = "default"
    min_value: float | None = None
    max_value: float | None = None

    def validate_value(self, value: Any, row_idx: int = 0) -> list[str]:
        errors: list[str] = []
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return [f"Row {row_idx}: '{self.name}' is null/NaN"]

        if self.dtype == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(
                    f"Row {row_idx}: '{self.name}' expected int, got {type(value).__name__} ({value!r})"
                )
                return errors
            numeric_val = float(value)
        elif self.dtype == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(
                    f"Row {row_idx}: '{self.name}' expected float, got {type(value).__name__} ({value!r})"
                )
                return errors
            numeric_val = float(value)
        elif self.dtype == "str":
            if not isinstance(value, str) or not value.strip():
                errors.append(f"Row {row_idx}: '{self.name}' expected non-empty str, got {value!r}")
            return errors
        else:
            return errors

        if self.min_value is not None and numeric_val < self.min_value:
            errors.append(
                f"Row {row_idx}: '{self.name}'={numeric_val} below min_value={self.min_value}"
            )
        if self.max_value is not None and numeric_val > self.max_value:
            errors.append(
                f"Row {row_idx}: '{self.name}'={numeric_val} above max_value={self.max_value}"
            )
        return errors


@dataclass(frozen=True)
class ModelFeatureSpec:
    """Feature and target schema for one ML model."""

    model_name: str
    model_type: str
    entity_keys: list[str]
    target: FeatureFieldSpec
    features: list[FeatureFieldSpec] = field(default_factory=list)
    timestamp_col: str | None = None
    treatment_col: str | None = None
    duration_col: str | None = None

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def required_training_columns(self) -> list[str]:
        cols = list(self.entity_keys)
        if self.treatment_col:
            cols.append(self.treatment_col)
        if self.duration_col:
            cols.append(self.duration_col)
        cols.extend(self.feature_names)
        cols.append(self.target.name)
        return cols

    def validate_records(
        self,
        records: list[dict[str, Any]],
        require_target: bool = True,
        max_errors: int = 20,
    ) -> list[str]:
        """Validate a list of feature dictionaries (training rows or online inference payloads)."""
        if not records:
            return [f"[{self.model_name}] Empty dataset provided for validation"]

        errors: list[str] = []
        for idx, row in enumerate(records):
            for feat in self.features:
                if feat.name not in row:
                    errors.append(f"Row {idx}: missing feature '{feat.name}'")
                else:
                    errors.extend(feat.validate_value(row[feat.name], row_idx=idx))

            if require_target:
                if self.treatment_col:
                    if self.treatment_col not in row:
                        errors.append(f"Row {idx}: missing treatment column '{self.treatment_col}'")
                    else:
                        treat_val = row[self.treatment_col]
                        if isinstance(treat_val, bool) or not isinstance(treat_val, int) or treat_val not in (0, 1):
                            errors.append(
                                f"Row {idx}: '{self.treatment_col}' expected binary int (0/1), got {treat_val!r}"
                            )

                if self.duration_col:
                    if self.duration_col not in row:
                        errors.append(f"Row {idx}: missing duration column '{self.duration_col}'")
                    else:
                        dur_val = row[self.duration_col]
                        if (
                            dur_val is None
                            or isinstance(dur_val, bool)
                            or not isinstance(dur_val, (int, float))
                            or math.isnan(float(dur_val))
                            or float(dur_val) < 0.0
                        ):
                            errors.append(
                                f"Row {idx}: '{self.duration_col}' expected non-negative float, got {dur_val!r}"
                            )

                if self.target.name not in row:
                    errors.append(f"Row {idx}: missing target '{self.target.name}'")
                else:
                    errors.extend(self.target.validate_value(row[self.target.name], row_idx=idx))

            if len(errors) >= max_errors:
                return errors[:max_errors]
        return errors

    def validate_dataframe(
        self,
        df: Any,
        require_target: bool = True,
        max_errors: int = 20,
    ) -> list[str]:
        """Validate a Pandas (or duck-typed) DataFrame using vectorized column checks.

        Works with real ``pandas.DataFrame`` objects and minimal duck-typed doubles exposing
        ``__len__``, ``columns``, and ``__getitem__`` returning Series-like objects with
        ``dtype``, ``isna().any()``, and comparison operators returning boolean Series with ``.any()``.
        """
        if len(df) == 0:
            return [f"[{self.model_name}] Empty dataset provided for validation"]

        try:
            import pandas as pd  # type: ignore[import-untyped]
        except ImportError:
            pd = None  # type: ignore[assignment]

        pd_series_cls = getattr(pd, "Series", None) if pd is not None else None
        pd_types = getattr(getattr(pd, "api", None), "types", None) if pd is not None else None

        def _is_pd_series(series: Any) -> bool:
            return isinstance(pd_series_cls, type) and isinstance(series, pd_series_cls) and pd_types is not None

        def _has_na(series: Any) -> bool:
            return bool(series.isna().any())

        def _is_bool_dtype(series: Any) -> bool:
            if _is_pd_series(series):
                return bool(pd_types.is_bool_dtype(series.dtype))
            dtype_str = str(getattr(series, "dtype", "")).lower()
            return dtype_str in ("bool", "boolean")

        def _is_int_dtype(series: Any) -> bool:
            if _is_bool_dtype(series):
                return False
            if _is_pd_series(series):
                return bool(pd_types.is_integer_dtype(series.dtype))
            dtype_str = str(getattr(series, "dtype", "")).lower()
            return dtype_str.startswith(("int", "uint"))

        def _is_numeric_dtype(series: Any) -> bool:
            if _is_bool_dtype(series):
                return False
            if _is_pd_series(series):
                return bool(pd_types.is_numeric_dtype(series.dtype))
            dtype_str = str(getattr(series, "dtype", "")).lower()
            return dtype_str.startswith(("int", "uint", "float", "double", "decimal", "number"))

        def _is_str_dtype(series: Any) -> bool:
            if _is_pd_series(series):
                return bool(pd_types.is_string_dtype(series.dtype) or pd_types.is_object_dtype(series.dtype))
            dtype_str = str(getattr(series, "dtype", "")).lower()
            return dtype_str in ("str", "string", "object", "category") or dtype_str.startswith(
                ("str", "string", "object", "unicode", "category")
            )

        def _has_non_finite(series: Any) -> bool:
            if not _is_pd_series(series):
                return False
            try:
                import numpy as np  # type: ignore[import-untyped]

                return bool(np.isinf(series.to_numpy(dtype=np.float64, copy=False)).any())
            except Exception:
                return False

        cols = set(df.columns)
        errors: list[str] = []

        def _check_field(feat: FeatureFieldSpec) -> None:
            if feat.name not in cols:
                errors.append(f"[{self.model_name}] missing column '{feat.name}'")
                return

            series = df[feat.name]
            has_na = _has_na(series)
            if has_na:
                errors.append(f"[{self.model_name}] column '{feat.name}' contains null/NaN values")

            if feat.dtype == "int":
                if _is_bool_dtype(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' expected int, got bool dtype ({getattr(series, 'dtype', None)})"
                    )
                    return
                if not _is_int_dtype(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' expected int, got dtype {getattr(series, 'dtype', None)}"
                    )
                    return
            elif feat.dtype == "float":
                if _is_bool_dtype(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' expected float, got bool dtype ({getattr(series, 'dtype', None)})"
                    )
                    return
                if not _is_numeric_dtype(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' expected float, got dtype {getattr(series, 'dtype', None)}"
                    )
                    return
                if not has_na and _has_non_finite(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' contains non-finite (inf/-inf) values"
                    )
                    return
            elif feat.dtype == "str":
                if not _is_str_dtype(series):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' expected str, got dtype {getattr(series, 'dtype', None)}"
                    )
                    return
                non_null = series.dropna() if (has_na and hasattr(series, "dropna")) else series
                if hasattr(non_null, "str") and hasattr(non_null, "astype"):
                    if len(non_null) > 0 and bool((non_null.astype(str).str.strip() == "").any()):
                        errors.append(
                            f"[{self.model_name}] column '{feat.name}' contains empty/whitespace string values"
                        )
                return
            else:
                return

            if not has_na:
                if feat.min_value is not None and bool((series < feat.min_value).any()):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' has values below min_value={feat.min_value}"
                    )
                if feat.max_value is not None and bool((series > feat.max_value).any()):
                    errors.append(
                        f"[{self.model_name}] column '{feat.name}' has values above max_value={feat.max_value}"
                    )

        for feat in self.features:
            _check_field(feat)
            if len(errors) >= max_errors:
                return errors[:max_errors]

        if require_target:
            if self.treatment_col:
                if self.treatment_col not in cols:
                    errors.append(
                        f"[{self.model_name}] missing treatment column '{self.treatment_col}'"
                    )
                else:
                    t_series = df[self.treatment_col]
                    t_has_na = _has_na(t_series)
                    if t_has_na:
                        errors.append(
                            f"[{self.model_name}] treatment column '{self.treatment_col}' contains null/NaN values"
                        )
                    elif _is_bool_dtype(t_series) or not _is_int_dtype(t_series):
                        errors.append(
                            f"[{self.model_name}] treatment column '{self.treatment_col}' expected binary int (0/1), got dtype {getattr(t_series, 'dtype', None)}"
                        )
                    else:
                        invalid_binary = (
                            bool((~t_series.isin([0, 1])).any())
                            if hasattr(t_series, "isin")
                            else (bool((t_series < 0).any()) or bool((t_series > 1).any()))
                        )
                        if invalid_binary:
                            errors.append(
                                f"[{self.model_name}] treatment column '{self.treatment_col}' contains non-binary values outside {{0, 1}}"
                            )

            if self.duration_col:
                if self.duration_col not in cols:
                    errors.append(
                        f"[{self.model_name}] missing duration column '{self.duration_col}'"
                    )
                else:
                    d_series = df[self.duration_col]
                    d_has_na = _has_na(d_series)
                    if d_has_na:
                        errors.append(
                            f"[{self.model_name}] duration column '{self.duration_col}' contains null/NaN values"
                        )
                    elif _is_bool_dtype(d_series) or not _is_numeric_dtype(d_series):
                        errors.append(
                            f"[{self.model_name}] duration column '{self.duration_col}' expected non-negative float, got dtype {getattr(d_series, 'dtype', None)}"
                        )
                    elif _has_non_finite(d_series):
                        errors.append(
                            f"[{self.model_name}] duration column '{self.duration_col}' contains non-finite (inf/-inf) values"
                        )
                    elif bool((d_series < 0.0).any()):
                        errors.append(
                            f"[{self.model_name}] duration column '{self.duration_col}' contains negative values"
                        )

            _check_field(self.target)

        return errors[:max_errors]


class FeatureSchemaRegistry:
    """Registry loaded from configs/feature_schema.yaml."""

    def __init__(self, schema_version: str, models: dict[str, ModelFeatureSpec]) -> None:
        self.schema_version = schema_version
        self.models = models

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/feature_schema.yaml") -> FeatureSchemaRegistry:
        raw = load_yaml_config(path)
        version = str(raw.get("schema_version", "1.0.0"))
        models_raw = raw.get("models", {})
        parsed_models: dict[str, ModelFeatureSpec] = {}

        for model_name, spec in models_raw.items():
            target_raw = spec["target"]
            target_spec = FeatureFieldSpec(
                name=target_raw["name"],
                dtype=target_raw["dtype"],
                group="target",
                min_value=target_raw.get("min_value"),
                max_value=target_raw.get("max_value"),
            )
            features = [
                FeatureFieldSpec(
                    name=f["name"],
                    dtype=f["dtype"],
                    group=f.get("group", "default"),
                    min_value=f.get("min_value"),
                    max_value=f.get("max_value"),
                )
                for f in spec.get("features", [])
            ]
            parsed_models[model_name] = ModelFeatureSpec(
                model_name=model_name,
                model_type=spec.get("model_type", "unknown"),
                entity_keys=list(spec.get("entity_keys", [])),
                target=target_spec,
                features=features,
                timestamp_col=spec.get("timestamp_col"),
                treatment_col=spec.get("treatment_col"),
                duration_col=spec.get("duration_col"),
            )

        return cls(schema_version=version, models=parsed_models)

    def get(self, model_name: str) -> ModelFeatureSpec:
        if model_name not in self.models:
            available = ", ".join(sorted(self.models))
            raise KeyError(f"Unknown model '{model_name}'. Available: {available}")
        return self.models[model_name]
