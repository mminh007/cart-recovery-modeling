"""Unit tests for YAML config loading, FeatureSchemaRegistry, and cloud-ready StorageConfig."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config_loader import load_yaml_config
from src.utils.feature_schema import FeatureSchemaRegistry
from src.utils.mlflow_config import initialize_experiments
from src.utils.storage import (
    StorageConfig,
    checkpoint_exists,
    get_storage_config,
    load_checkpoint,
    read_tabular_records,
    save_checkpoint,
    write_tabular_records,
)


def test_load_all_yaml_configs() -> None:
    """Verify every YAML config in configs/ loads cleanly."""
    config_root = Path("configs")
    yaml_files = list(config_root.rglob("*.yaml"))
    assert len(yaml_files) >= 10

    for cfg_file in yaml_files:
        parsed = load_yaml_config(cfg_file)
        assert isinstance(parsed, dict)
        assert len(parsed) > 0, f"Empty parsed dict for {cfg_file}"


def test_feature_schema_registry_loads_all_five_models() -> None:
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    assert registry.schema_version == "1.1.0"
    expected_models = {
        "intent_classifier",
        "churn_predictor",
        "uplift_model",
        "timing_optimizer",
        "channel_selector",
    }
    assert set(registry.models.keys()) == expected_models

    intent_spec = registry.get("intent_classifier")
    assert intent_spec.target.name == "purchased_within_7d"
    assert len(intent_spec.features) == 21
    assert "has_removed_from_cart" not in intent_spec.feature_names
    assert {
        "session_unique_products",
        "views_per_unique_product",
        "is_electronics",
        "cart_price_vs_cat_median",
        "prior_total_spend",
    }.issubset(intent_spec.feature_names)

    churn_spec = registry.get("churn_predictor")
    assert churn_spec.target.name == "churned_30d"
    assert len(churn_spec.features) == 19
    assert {
        "active_span_days",
        "active_days",
        "unique_products",
        "unique_categories",
        "unique_brands",
        "std_price_viewed",
        "price_vs_cat_median",
        "avg_session_dur_sec",
        "views_per_unique_product",
        "recency_to_tenure_ratio",
        "momentum_3d_ratio",
    }.issubset(churn_spec.feature_names)


def test_feature_schema_validation_catches_invalid_rows() -> None:
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    intent_spec = registry.get("intent_classifier")

    valid_row = {
        "session_duration_sec": 120.5,
        "session_views_count": 5,
        "session_categories_count": 2,
        "session_brands_count": 2,
        "session_unique_products": 3,
        "views_per_unique_product": 1.67,
        "cart_items_count": 1,
        "cart_total_value": 299.99,
        "cart_avg_price": 299.99,
        "cart_max_price": 299.99,
        "is_electronics": 1,
        "cart_price_vs_cat_median": 1.15,
        "prior_sessions_count": 3,
        "prior_views_count": 12,
        "prior_purchases_count": 1,
        "prior_total_spend": 199.0,
        "prior_conversion_rate": 0.33,
        "days_since_first_seen": 10.0,
        "event_hour": 21,
        "day_of_week": 4,
        "is_weekend": 0,
        "purchased_within_7d": 1,
    }
    assert intent_spec.validate_records([valid_row]) == []

    # Out-of-range hour and invalid binary target
    bad_row = dict(valid_row)
    bad_row["event_hour"] = 28
    bad_row["purchased_within_7d"] = 2
    errors = intent_spec.validate_records([bad_row])
    assert len(errors) == 2
    assert any("event_hour" in e for e in errors)
    assert any("purchased_within_7d" in e for e in errors)


def test_storage_config_cloud_uri_resolution(tmp_path: Path) -> None:
    s3_cfg = StorageConfig(backend="s3", s3_bucket_uri="s3://my-ml-bucket")
    assert (
        s3_cfg.resolve_uri("processed/ml/intent_train.parquet")
        == "s3://my-ml-bucket/processed/ml/intent_train.parquet"
    )

    gcs_cfg = StorageConfig(backend="gcs", gcs_bucket_uri="gs://my-gcs-lake/")
    assert (
        gcs_cfg.resolve_uri("/raw/rees46/2019-Oct.csv")
        == "gs://my-gcs-lake/raw/rees46/2019-Oct.csv"
    )

    sample = [{"user_id": 101, "score": 0.85}, {"user_id": 102, "score": 0.12}]
    out_file = tmp_path / "sample.parquet"
    write_tabular_records(sample, out_file)
    roundtrip = read_tabular_records(out_file)
    assert roundtrip == sample


def test_mlflow_experiment_initialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    exps = initialize_experiments()
    assert len(exps) == 7
    assert "intent_classifier" in exps
    assert "llm_dpo" in exps


def test_storage_gdrive_backend_and_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive_root = tmp_path / "MyDrive" / "cart-abandonment"
    monkeypatch.setenv("STORAGE_BACKEND", "gdrive")
    monkeypatch.setenv("GDRIVE_ROOT", str(gdrive_root))

    cfg = get_storage_config()
    assert cfg.backend == "gdrive"
    resolved = cfg.resolve_uri("processed/ml/intent_train.parquet")
    assert Path(resolved) == gdrive_root / "processed" / "ml" / "intent_train.parquet"

    cp_dir = tmp_path / "checkpoints"
    assert checkpoint_exists("stage_1", cp_dir) is False
    saved_path = save_checkpoint("stage_1", {"step": 1, "rows": 42}, cp_dir)
    assert saved_path.exists()
    assert checkpoint_exists("stage_1", cp_dir) is True
    loaded = load_checkpoint("stage_1", cp_dir)
    assert loaded["step"] == 1
    assert loaded["rows"] == 42

    with pytest.raises(ValueError, match="Invalid checkpoint name"):
        save_checkpoint("../escape", {"bad": True}, cp_dir)


def test_feature_schema_validates_treatment_and_duration_columns() -> None:
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")

    uplift_spec = registry.get("uplift_model")
    valid_uplift = {
        "treatment": 1,
        "recency": 3,
        "history": 120.0,
        "mens": 1,
        "womens": 0,
        "newbie": 0,
        "zip_urban": 1,
        "zip_surburban": 0,
        "zip_rural": 0,
        "channel_web": 1,
        "channel_phone": 0,
        "channel_multichannel": 0,
        "conversion": 1,
    }
    assert uplift_spec.validate_records([valid_uplift]) == []

    bad_uplift = dict(valid_uplift, treatment=2)
    uplift_errors = uplift_spec.validate_records([bad_uplift])
    assert any("treatment" in err for err in uplift_errors)

    missing_treat = {k: v for k, v in valid_uplift.items() if k != "treatment"}
    assert any("treatment" in err for err in uplift_spec.validate_records([missing_treat]))

    timing_spec = registry.get("timing_optimizer")
    valid_timing = {
        "hours_until_return": 12.5,
        "abandon_hour": 14,
        "abandon_day_of_week": 2,
        "is_weekend": 0,
        "cart_total_value": 150.0,
        "prior_sessions_count": 2,
        "preferred_active_hour": 19,
        "event_returned": 1,
    }
    assert timing_spec.validate_records([valid_timing]) == []

    bad_timing = dict(valid_timing, hours_until_return=-3.0)
    assert any("hours_until_return" in err for err in timing_spec.validate_records([bad_timing]))
