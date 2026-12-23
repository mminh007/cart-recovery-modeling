from __future__ import annotations

import csv
import math
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest

from scripts.download_datasets import generate_synthetic_demo_data
from src.data_prep.feature_engineering import run_feature_pipeline
from src.data_prep.quality_filter import validate_raw_directory
from src.data_prep.rees46_duckdb import process_rees46_duckdb
from src.data_prep.rees46_processor import process_rees46_directory
from src.utils.feature_schema import FeatureSchemaRegistry


def _read_parquet_records(path: str | Path) -> list[dict[str, object]]:
    con = duckdb.connect()
    try:
        rel = con.execute("SELECT * FROM read_parquet(?)", [str(path)])
        cols = [d[0] for d in rel.description]
        return [dict(zip(cols, row)) for row in rel.fetchall()]
    finally:
        con.close()


def test_quality_filter_tolerates_bounded_null_user_session_and_optional_criteo(
    tmp_path: Path,
) -> None:
    generate_synthetic_demo_data(tmp_path, seed=7, n_users=40)
    # Remove unused criteo_uplift folder to simulate default real Kaggle download
    for f in (tmp_path / "criteo_uplift").glob("*"):
        f.unlink()
    (tmp_path / "criteo_uplift").rmdir()

    # Inject ~2% empty user_session rows into REES46 CSV (within <= 5% tolerance)
    rees_csv = next((tmp_path / "rees46").glob("*.csv"))
    rows = list(csv.reader(rees_csv.open("r", encoding="utf-8")))
    header, body = rows[0], rows[1:]
    sess_idx = header.index("user_session")
    for i in range(0, min(len(body), 50), 40):
        body[i][sess_idx] = ""
    with rees_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(body)

    report = validate_raw_directory(tmp_path)
    assert report["overall_passed"] is True
    assert report["datasets"]["criteo_uplift"]["status"] == "optional_missing"


def test_quality_filter_rejects_excessive_null_user_session(tmp_path: Path) -> None:
    generate_synthetic_demo_data(tmp_path, seed=7, n_users=40)
    rees_csv = next((tmp_path / "rees46").glob("*.csv"))
    rows = list(csv.reader(rees_csv.open("r", encoding="utf-8")))
    header, body = rows[0], rows[1:]
    sess_idx = header.index("user_session")
    # Inject ~10% empty user_session rows (above 5% tolerance)
    for i in range(0, len(body), 10):
        body[i][sess_idx] = ""
    with rees_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(body)

    report = validate_raw_directory(tmp_path)
    assert report["overall_passed"] is False
    assert report["datasets"]["rees46"]["passed"] is False
    file_issues = report["datasets"]["rees46"]["files"][0]["issues"]
    assert any("user_session" in msg for msg in file_issues)


def test_download_versioned_kaggle_datasets_normalizes_and_omits_criteo(tmp_path: Path) -> None:
    from scripts.download_datasets import download_versioned_kaggle_datasets

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool = False) -> None:
        calls.append(cmd)

    with (
        patch("scripts.download_datasets.shutil.which", return_value="/usr/bin/kaggle"),
        patch("scripts.download_datasets.subprocess.run", side_effect=fake_run),
    ):
        out = download_versioned_kaggle_datasets(tmp_path, raw_version="v1")

    assert out == tmp_path / "raw" / "Abadon_data_raw_v1"
    assert out.is_dir()
    downloaded_slugs = [cmd[cmd.index("-d") + 1] for cmd in calls]
    assert len(downloaded_slugs) == 3
    assert all("criteo" not in s for s in downloaded_slugs)
    assert any("ecommerce-behavior" in s for s in downloaded_slugs)
    assert any("hillstrom" in s for s in downloaded_slugs)
    assert any("tiki" in s for s in downloaded_slugs)

    # include_criteo=True downloads all 4
    calls.clear()
    with (
        patch("scripts.download_datasets.shutil.which", return_value="/usr/bin/kaggle"),
        patch("scripts.download_datasets.subprocess.run", side_effect=fake_run),
    ):
        out_all = download_versioned_kaggle_datasets(
            tmp_path, raw_version="Abadon_data_raw_v2", include_criteo=True
        )
    assert out_all == tmp_path / "raw" / "Abadon_data_raw_v2"
    downloaded_slugs_all = [cmd[cmd.index("-d") + 1] for cmd in calls]
    assert len(downloaded_slugs_all) == 4
    assert any("criteo" in s for s in downloaded_slugs_all)


def test_duckdb_handles_null_sessions_zero_prices_and_matches_reference(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=42, n_users=80)
    rees_csv = next((raw_dir / "rees46").glob("*.csv"))

    # Inject edge cases: missing user_session, blank category_code, and price=0.0
    with rees_csv.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["2019-10-03 10:00:00 UTC", "view", 999001, 1, "", "", "0.00", 510000001, ""])
        w.writerow(["2019-10-03 10:02:00 UTC", "cart", 999001, 1, "", "", "0.00", 510000001, ""])

    ref_splits = process_rees46_directory(raw_dir / "rees46")
    out_dir = tmp_path / "duckdb_out"
    paths = process_rees46_duckdb(
        rees46_dir=raw_dir / "rees46",
        output_dir=out_dir,
        schema_path="configs/feature_schema.yaml",
        memory_limit="1GB",
        threads=2,
    )

    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    model_map = {
        "intent_train": "intent_classifier",
        "intent_eval": "intent_classifier",
        "churn_train": "churn_predictor",
        "churn_eval": "churn_predictor",
        "timing_train": "timing_optimizer",
        "timing_eval": "timing_optimizer",
    }
    all_intent_records: list[dict[str, object]] = []
    for table_name, model_key in model_map.items():
        assert table_name in paths
        records = _read_parquet_records(paths[table_name])
        assert len(records) == len(ref_splits[table_name])
        errors = registry.get(model_key).validate_records(records, require_target=True)
        assert errors == []
        # Verify zero NaN/Inf across all float values
        for row in records:
            for val in row.values():
                if isinstance(val, float):
                    assert math.isfinite(val)
        # Target positive counts must match leakage-free reference processor
        target_col = registry.get(model_key).target.name
        ref_pos = sum(int(r[target_col]) for r in ref_splits[table_name])
        assert sum(int(r[target_col]) for r in records) == ref_pos
        if table_name.startswith("intent_"):
            all_intent_records.extend(records)

    anon_rows = [r for r in all_intent_records if r["user_session"] == "anon-510000001"]
    assert len(anon_rows) == 1
    assert anon_rows[0]["cart_price_vs_cat_median"] == 0.0
    assert math.isfinite(float(anon_rows[0]["cart_price_vs_cat_median"]))


def test_run_feature_pipeline_uses_duckdb_engine(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=11, n_users=50)
    summary = run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=tmp_path / "ml",
        llm_output_dir=tmp_path / "llm",
        rees46_engine="duckdb",
    )
    assert summary["rees46_engine"] == "duckdb"
    assert summary["tables"]["intent_train"]["rows"] > 0


def test_duckdb_drops_malformed_overflow_ids_safely(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=42, n_users=40)
    rees_csv = next((raw_dir / "rees46").glob("*.csv"))
    with rees_csv.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["2019-10-03 10:03:00 UTC", "view", "1e30", 1, "", "", "10.00", "inf", "bad-uid"])
        w.writerow(["2019-10-03 10:04:00 UTC", "view", "1e30", 1, "", "", "10.00", "-inf", "bad-uid2"])
        w.writerow(["2019-10-03 10:05:00 UTC", "cart", "1e30", 1, "", "", "15.00", 510000001, "bad-pid"])

    paths = process_rees46_duckdb(
        rees46_dir=raw_dir / "rees46",
        output_dir=tmp_path / "duckdb_out",
        schema_path="configs/feature_schema.yaml",
        memory_limit="1GB",
        threads=2,
    )
    intent_rows = _read_parquet_records(paths["intent_train"]) + _read_parquet_records(
        paths["intent_eval"]
    )
    sessions = {r["user_session"] for r in intent_rows}
    assert "bad-uid" not in sessions
    assert "bad-uid2" not in sessions
    assert "bad-pid" in sessions


def test_run_feature_pipeline_respects_rees46_engine_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REES46_ENGINE", "memory")
    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=11, n_users=40)
    summary = run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=tmp_path / "ml",
        llm_output_dir=tmp_path / "llm",
    )
    assert summary["rees46_engine"] == "memory"
    assert summary["tables"]["intent_train"]["rows"] > 0


def test_resolve_rees46_engine_explicit_overrides_use_chunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data_prep.feature_engineering import _resolve_rees46_engine

    assert _resolve_rees46_engine("duckdb", use_chunked=True) == "duckdb"
    assert _resolve_rees46_engine("memory", use_chunked=True) == "memory"
    assert _resolve_rees46_engine(None, use_chunked=True) == "chunked"
    assert _resolve_rees46_engine("", use_chunked=True) == "chunked"

    monkeypatch.setenv("REES46_ENGINE", "bogus_engine")
    with pytest.raises(ValueError, match="bogus_engine"):
        _resolve_rees46_engine(None, use_chunked=False)
