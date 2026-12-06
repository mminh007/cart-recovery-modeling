"""Unit & integration tests for dataset ingestion, quality validation, and feature engineering."""

from __future__ import annotations

import csv
from pathlib import Path

from scripts.download_datasets import generate_synthetic_demo_data
from src.data_prep.chunked_io import (
    CheckpointManager,
    ChunkedCSVReader,
    PartitionWriter,
    PipelineStatus,
    partition_user_ids,
    scan_user_ids_chunked,
)
from src.data_prep.feature_engineering import run_feature_pipeline
from src.data_prep.quality_filter import validate_raw_directory
from src.data_prep.rees46_processor import process_rees46_chunked, process_rees46_directory
from src.utils.storage import read_tabular_records


def test_end_to_end_synthetic_ingestion_validation_and_features(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    ml_out = tmp_path / "processed" / "ml"
    llm_out = tmp_path / "processed" / "llm"

    generated = generate_synthetic_demo_data(raw_dir, seed=7, n_users=80)
    assert set(generated.keys()) == {"rees46", "hillstrom", "criteo", "tiki"}

    quality = validate_raw_directory(raw_dir)
    assert quality["overall_passed"] is True

    summary = run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=ml_out,
        llm_output_dir=llm_out,
        schema_path="configs/feature_schema.yaml",
    )
    assert summary["vietnamese_catalog_items"] == 8
    assert len(summary["tables"]) == 10

    intent_rows = read_tabular_records(ml_out / "intent_train.parquet")
    assert len(intent_rows) > 0
    assert {"purchased_within_7d", "cart_total_value", "prior_sessions_count"}.issubset(
        intent_rows[0].keys()
    )

    uplift_rows = read_tabular_records(ml_out / "uplift_train.parquet")
    assert len(uplift_rows) == 480  # 80% of 600 synthetic Hillstrom rows


def test_rees46_processor_prevents_temporal_leakage(tmp_path: Path) -> None:
    """Verify future purchases within 7d set target=1 WITHOUT leaking into prior_purchases_count."""
    rees_dir = tmp_path / "rees46"
    rees_dir.mkdir(parents=True)
    csv_file = rees_dir / "leakage_check.csv"

    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "event_time",
            "event_type",
            "product_id",
            "category_id",
            "category_code",
            "brand",
            "price",
            "user_id",
            "user_session",
        ])
        # Session 1: User views & abandons cart on Oct 5 (0 prior purchases!)
        writer.writerow([
            "2019-10-05 10:00:00 UTC", "view", 1001, 2053, "electronics.smartphone", "apple", "999.00", 777, "sess-1"
        ])
        writer.writerow([
            "2019-10-05 10:02:00 UTC", "cart", 1001, 2053, "electronics.smartphone", "apple", "999.00", 777, "sess-1"
        ])
        # Session 2: User comes back 2 days later (Oct 7) and purchases!
        writer.writerow([
            "2019-10-07 14:00:00 UTC", "purchase", 1001, 2053, "electronics.smartphone", "apple", "999.00", 777, "sess-2"
        ])
        # Session 3: User abandons another cart on Oct 10 (now SHOULD have 1 prior purchase, 0 future purchase!)
        writer.writerow([
            "2019-10-10 09:00:00 UTC", "cart", 1002, 2053, "electronics.smartphone", "samsung", "499.00", 777, "sess-3"
        ])

    tables = process_rees46_directory(rees_dir)
    all_intent = tables["intent_train"] + (
        tables["intent_eval"] if tables["intent_eval"] != tables["intent_train"] else []
    )
    by_sess = {r["user_session"]: r for r in all_intent}

    assert by_sess["sess-1"]["prior_purchases_count"] == 0
    assert by_sess["sess-1"]["purchased_within_7d"] == 1

    assert by_sess["sess-3"]["prior_purchases_count"] == 1
    assert by_sess["sess-3"]["purchased_within_7d"] == 0


def test_chunked_csv_reader_partition_writer_and_checkpoint_manager(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user_id", "event_type"])
        for i in range(10):
            writer.writerow([100 + i, "view"])

    reader = ChunkedCSVReader(csv_path, chunk_size=4)
    chunks = list(reader.iter_dict_chunks())
    assert [len(c) for c in chunks] == [4, 4, 2]

    uids = scan_user_ids_chunked(csv_path, chunk_size=4)
    assert uids == set(range(100, 110))
    parts = partition_user_ids(uids, n_partitions=3)
    assert sum(len(p) for p in parts) == 10
    assert set().union(*parts) == uids

    part_writer = PartitionWriter(tmp_path / "parts")
    assert part_writer.has_partition("partition_0") is False
    part_writer.write_partition("partition_0", {"intent": [{"user_id": 100}]})
    assert part_writer.has_partition("partition_0") is True
    assert part_writer.read_partition("partition_0") == {"intent": [{"user_id": 100}]}
    part_writer.cleanup()
    assert part_writer.has_partition("partition_0") is False

    cp = CheckpointManager(tmp_path / "cp")
    assert cp.is_completed("partition_0") is False
    cp.mark_completed("partition_0", metadata={"rows": 10})
    assert cp.is_completed("partition_0") is True
    assert cp.get_metadata("partition_0") == {"rows": 10}

    # Reload from disk to verify persistence across sessions
    cp_reloaded = CheckpointManager(tmp_path / "cp")
    assert cp_reloaded.is_completed("partition_0") is True
    assert cp_reloaded.completed_count == 1

    ps = PipelineStatus(tmp_path / "status" / "pipeline_status.json")
    assert ps.is_stage_done("preprocess") is False
    ps.update_stage("preprocess", "completed", rows=10)
    ps_reloaded = PipelineStatus(tmp_path / "status" / "pipeline_status.json")
    assert ps_reloaded.is_stage_done("preprocess") is True


def test_process_rees46_chunked_matches_in_memory_and_resumes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=11, n_users=40)
    rees_dir = raw_dir / "rees46"

    in_mem = process_rees46_directory(rees_dir)

    out_dir = tmp_path / "chunked_out"
    cp_dir = tmp_path / "checkpoints"
    output_paths = process_rees46_chunked(
        rees46_dir=rees_dir,
        output_dir=out_dir,
        chunk_size=50,
        n_partitions=4,
        n_workers=2,
        checkpoint_dir=cp_dir,
    )

    assert set(output_paths.keys()) == {
        "intent_train",
        "intent_eval",
        "churn_train",
        "churn_eval",
        "timing_train",
        "timing_eval",
    }

    # Parity: same total row counts as in-memory processor
    chunked_intent = read_tabular_records(output_paths["intent_train"]) + read_tabular_records(
        output_paths["intent_eval"]
    )
    in_mem_intent = in_mem["intent_train"] + in_mem["intent_eval"]
    assert len(chunked_intent) == len(in_mem_intent)

    chunked_churn = read_tabular_records(output_paths["churn_train"]) + read_tabular_records(
        output_paths["churn_eval"]
    )
    in_mem_churn = in_mem["churn_train"] + in_mem["churn_eval"]
    assert len(chunked_churn) == len(in_mem_churn)

    # All 4 partitions should be checkpointed; a second call should resume cleanly
    cp = CheckpointManager(cp_dir)
    assert cp.completed_count == 4

    resumed_paths = process_rees46_chunked(
        rees46_dir=rees_dir,
        output_dir=out_dir,
        chunk_size=50,
        n_partitions=4,
        n_workers=2,
        checkpoint_dir=cp_dir,
    )
    assert set(resumed_paths.keys()) == set(output_paths.keys())
    resumed_intent = read_tabular_records(resumed_paths["intent_train"]) + read_tabular_records(
        resumed_paths["intent_eval"]
    )
    assert len(resumed_intent) == len(in_mem_intent)


def test_feature_pipeline_supports_chunked_mode(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    ml_out = tmp_path / "processed" / "ml"
    llm_out = tmp_path / "processed" / "llm"
    cp_dir = tmp_path / "cp"

    generate_synthetic_demo_data(raw_dir, seed=19, n_users=45)
    summary = run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=ml_out,
        llm_output_dir=llm_out,
        schema_path="configs/feature_schema.yaml",
        use_chunked=True,
        n_partitions=3,
        chunk_size=100,
        checkpoint_dir=cp_dir,
    )
    assert len(summary["tables"]) == 10
    assert (ml_out / "intent_train.parquet").exists()
    assert (ml_out / "churn_train.parquet").exists()
    assert (ml_out / "timing_train.parquet").exists()
    assert (ml_out / "uplift_train.parquet").exists()
    assert (ml_out / "channel_train.parquet").exists()


def test_rees46_handles_nan_and_whitespace_session_and_ids(tmp_path: Path) -> None:
    import math
    from src.data_prep.rees46_processor import _ingest_event_row

    sessions: dict = {}
    purchases: dict = {}
    # Simulate pandas NaN float for user_session and whitespace
    row_nan = {
        "event_time": "2019-10-05 10:00:00 UTC",
        "event_type": "cart",
        "price": "49.99",
        "category_code": float("nan"),
        "brand": float("nan"),
        "user_id": 42,
        "user_session": float("nan"),
    }
    row_ws = {
        "event_time": "2019-10-05 10:05:00 UTC",
        "event_type": "view",
        "price": float("nan"),
        "category_code": "   ",
        "brand": "nan",
        "user_id": 42,
        "user_session": "   ",
    }
    row_bad_uid = {
        "event_time": "2019-10-05 10:10:00 UTC",
        "event_type": "view",
        "price": "10.0",
        "user_id": float("nan"),
        "user_session": "s1",
    }

    assert _ingest_event_row(row_nan, sessions, purchases) is not None
    assert _ingest_event_row(row_ws, sessions, purchases) is not None
    assert _ingest_event_row(row_bad_uid, sessions, purchases) is None

    assert (42, "anon-42") in sessions
    assert (42, "nan") not in sessions
    assert (42, "") not in sessions
    assert sessions[(42, "anon-42")].carts_count == 1
    assert sessions[(42, "anon-42")].views_count == 1
    assert not math.isnan(sessions[(42, "anon-42")].cart_prices[0])


def test_process_rees46_chunked_partial_resume_parity_and_fingerprint_guard(tmp_path: Path) -> None:
    import pytest

    raw_dir = tmp_path / "raw"
    generate_synthetic_demo_data(raw_dir, seed=17, n_users=45)
    rees_dir = raw_dir / "rees46"
    in_mem = process_rees46_directory(rees_dir)

    out_dir = tmp_path / "chunked_out"
    cp_dir = tmp_path / "checkpoints"
    paths = process_rees46_chunked(
        rees46_dir=rees_dir,
        output_dir=out_dir,
        chunk_size=50,
        n_partitions=4,
        n_workers=2,
        checkpoint_dir=cp_dir,
    )

    # Full content parity across intent, churn, AND timing
    for base in ("intent", "churn", "timing"):
        chunked_all = read_tabular_records(paths[f"{base}_train"]) + read_tabular_records(
            paths[f"{base}_eval"]
        )
        in_mem_all = in_mem[f"{base}_train"] + in_mem[f"{base}_eval"]
        assert chunked_all == in_mem_all

    # Simulate partial completion (only partitions 0 and 1 done; remove 2 and 3)
    cp = CheckpointManager(cp_dir)
    cp._state["completed_partitions"] = ["partition_0", "partition_1"]
    cp._save()
    (cp_dir / "partitions" / "partition_2.json").unlink(missing_ok=True)
    (cp_dir / "partitions" / "partition_3.json").unlink(missing_ok=True)

    resumed_paths = process_rees46_chunked(
        rees46_dir=rees_dir,
        output_dir=out_dir,
        chunk_size=50,
        n_partitions=4,
        n_workers=2,
        checkpoint_dir=cp_dir,
    )
    assert CheckpointManager(cp_dir).completed_count == 4
    resumed_timing = read_tabular_records(resumed_paths["timing_train"]) + read_tabular_records(
        resumed_paths["timing_eval"]
    )
    assert resumed_timing == in_mem["timing_train"] + in_mem["timing_eval"]

    # Changing n_partitions against existing checkpoint must fail fast
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        process_rees46_chunked(
            rees46_dir=rees_dir,
            output_dir=out_dir,
            chunk_size=50,
            n_partitions=8,
            checkpoint_dir=cp_dir,
        )

    # Corrupt 0-byte checkpoint JSON must recover instead of crashing
    corrupt_dir = tmp_path / "corrupt_cp"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "pipeline_checkpoint.json").write_text("", encoding="utf-8")
    recovered = CheckpointManager(corrupt_dir)
    assert recovered.completed_count == 0


def test_rees46_right_censoring_and_adaptive_churn_cutoff(tmp_path: Path) -> None:
    from src.utils.feature_schema import FeatureSchemaRegistry

    rees_dir = tmp_path / "rees46_long"
    rees_dir.mkdir(parents=True)
    csv_file = rees_dir / "2019-Oct-span25d.csv"

    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "event_time",
            "event_type",
            "product_id",
            "category_id",
            "category_code",
            "brand",
            "price",
            "user_id",
            "user_session",
        ])
        # Build a 25-day span: Oct 1 -> Oct 26
        # Users 101..106 abandon carts early (Oct 3..Oct 10) -> MUST be included
        for i, uid in enumerate(range(101, 107)):
            day = 3 + i
            writer.writerow([
                f"2019-10-{day:02d} 10:00:00 UTC", "view", 1000 + i, 1, "electronics.smartphone", "apple", "500.00", uid, f"early-{uid}"
            ])
            writer.writerow([
                f"2019-10-{day:02d} 10:02:00 UTC", "view", 1000 + i, 1, "electronics.smartphone", "apple", "500.00", uid, f"early-{uid}"
            ])
            writer.writerow([
                f"2019-10-{day:02d} 10:05:00 UTC", "cart", 1000 + i, 1, "electronics.smartphone", "apple", "500.00", uid, f"early-{uid}"
            ])
            if i % 2 == 0:
                # Active again after Oct 12 (non-churned in 14d window Oct 12..Oct 26)
                writer.writerow([
                    f"2019-10-{day + 12:02d} 12:00:00 UTC", "purchase", 1000 + i, 1, "electronics.smartphone", "apple", "500.00", uid, f"ret-{uid}"
                ])

        # User 201 abandons cart on Oct 23 (within last 7 days before Oct 26 max_ts) -> MUST be right-censored
        writer.writerow([
            "2019-10-23 15:00:00 UTC", "view", 2001, 2, "apparel.shoes", "nike", "80.00", 201, "censored-sess"
        ])
        writer.writerow([
            "2019-10-23 15:02:00 UTC", "cart", 2001, 2, "apparel.shoes", "nike", "80.00", 201, "censored-sess"
        ])
        # Anchor end of dataset at Oct 26 15:00 UTC
        writer.writerow([
            "2019-10-26 15:00:00 UTC", "view", 2002, 2, "apparel.shoes", "nike", "80.00", 202, "end-anchor"
        ])

    in_mem = process_rees46_directory(rees_dir)
    all_intent = in_mem["intent_train"] + in_mem["intent_eval"]
    all_timing = in_mem["timing_train"] + in_mem["timing_eval"]
    all_churn = in_mem["churn_train"] + in_mem["churn_eval"]

    # Right-censoring: censored-sess (Oct 23, within 7d of Oct 26) MUST NOT appear in intent or timing
    intent_sessions = {r["user_session"] for r in all_intent}
    timing_sessions = {r["user_session"] for r in all_timing}
    assert "censored-sess" not in intent_sessions
    assert "censored-sess" not in timing_sessions
    assert "early-101" in intent_sessions

    # Adaptive end-anchored churn cutoff for 25-day span: cutoff_ts == max_ts - 14 days == 2019-10-12 15:00:00+00:00
    assert all(r["cutoff_time"] == "2019-10-12T15:00:00+00:00" for r in all_churn)

    # New v1.1.0 schema validation must pass on generated tables
    registry = FeatureSchemaRegistry.from_yaml("configs/feature_schema.yaml")
    assert registry.get("intent_classifier").validate_records(all_intent, require_target=True) == []
    assert registry.get("churn_predictor").validate_records(all_churn, require_target=True) == []

    # Check chunked parity including new features, right-censoring & churn split
    out_dir = tmp_path / "chunked_out"
    cp_dir = tmp_path / "cp"
    paths = process_rees46_chunked(
        rees46_dir=rees_dir,
        output_dir=out_dir,
        chunk_size=5,
        n_partitions=3,
        n_workers=2,
        checkpoint_dir=cp_dir,
        schema_path="configs/feature_schema.yaml",
    )
    for base in ("intent", "churn", "timing"):
        chunked_all = read_tabular_records(paths[f"{base}_train"]) + read_tabular_records(
            paths[f"{base}_eval"]
        )
        assert chunked_all == in_mem[f"{base}_train"] + in_mem[f"{base}_eval"]


def test_synthetic_demo_data_carries_predictive_signal(tmp_path: Path) -> None:
    from src.evaluation.ml_metrics import compute_binary_auc_roc

    raw_dir = tmp_path / "raw_signal"
    ml_out = tmp_path / "processed" / "ml"
    llm_out = tmp_path / "processed" / "llm"

    generate_synthetic_demo_data(raw_dir, seed=42, n_users=220)
    run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=ml_out,
        llm_output_dir=llm_out,
        schema_path="configs/feature_schema.yaml",
    )

    intent_rows = read_tabular_records(ml_out / "intent_train.parquet") + read_tabular_records(
        ml_out / "intent_eval.parquet"
    )
    y_intent = [int(r["purchased_within_7d"]) for r in intent_rows]
    s_intent = [float(r["session_views_count"]) for r in intent_rows]
    assert compute_binary_auc_roc(y_intent, s_intent) >= 0.78

    churn_rows = read_tabular_records(ml_out / "churn_train.parquet") + read_tabular_records(
        ml_out / "churn_eval.parquet"
    )
    # More sessions -> LESS likely to churn (so -sessions_count_30d predicts churned_30d == 1)
    y_churn = [int(r["churned_30d"]) for r in churn_rows]
    s_churn = [-float(r["sessions_count_30d"]) for r in churn_rows]
    assert compute_binary_auc_roc(y_churn, s_churn) >= 0.72
