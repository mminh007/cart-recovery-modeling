"""Out-of-core DuckDB processor for 100M+ row REES46 clickstream datasets.

Produces leakage-free Intent, Churn, and Survival Timing Parquet tables matching
`src/data_prep/rees46_processor.py` and `configs/feature_schema.yaml` v1.1.0.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.utils.feature_schema import FeatureSchemaRegistry

_TABLE_MODEL_MAP: dict[str, str] = {
    "intent_train": "intent_classifier",
    "intent_eval": "intent_classifier",
    "churn_train": "churn_predictor",
    "churn_eval": "churn_predictor",
    "timing_train": "timing_optimizer",
    "timing_eval": "timing_optimizer",
}


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_path(path: Path) -> str:
    return _sql_quote(path.resolve().as_posix())


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _ts_literal(dt: datetime) -> str:
    iso = _as_utc(dt).strftime("%Y-%m-%d %H:%M:%S.%f+00")
    return f"TIMESTAMPTZ {_sql_quote(iso)}"


def _build_csv_source_sql(csv_files: list[Path], max_rows_per_file: int | None) -> str:
    opts = (
        "header = true, auto_detect = true, all_varchar = true, "
        "union_by_name = true, null_padding = true, strict_mode = false"
    )
    if max_rows_per_file is None:
        paths_sql = ", ".join(_sql_path(p) for p in csv_files)
        return f"SELECT * FROM read_csv([{paths_sql}], {opts})"

    limit = max(0, int(max_rows_per_file))
    parts = [f"(SELECT * FROM read_csv({_sql_path(p)}, {opts}) LIMIT {limit})" for p in csv_files]
    return " UNION ALL ".join(parts)


def _build_preferred_hour_expr(hour_count_cols: list[str], fallback_col: str) -> str:
    """Return a SQL CASE expression choosing argmax hour across prior-session hour counts.

    Ties break deterministically toward the smallest hour (0..23). Falls back to
    `fallback_col` when the user has zero prior sessions.
    """
    branches: list[str] = []
    for h in range(24):
        col = hour_count_cols[h]
        conds = [f"{col} >= {hour_count_cols[other]}" for other in range(24) if other != h]
        branches.append(f"WHEN {' AND '.join(conds)} THEN CAST({h} AS BIGINT)")
    return f"CASE WHEN prior_sessions = 0 THEN {fallback_col} {' '.join(branches)} ELSE {fallback_col} END"


def _validate_parquet_with_duckdb(
    con: Any,
    table_name: str,
    parquet_path: Path,
    model_key: str,
    registry: FeatureSchemaRegistry,
) -> None:
    """Validate exported Parquet table against FeatureSchemaRegistry directly in DuckDB."""
    spec = registry.get(model_key)
    p_sql = _sql_path(parquet_path)
    desc_rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({p_sql})").fetchall()
    col_types = {str(r[0]): str(r[1]).upper() for r in desc_rows}

    int_types = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT"}
    float_types = int_types | {"FLOAT", "DOUBLE", "REAL", "DECIMAL"}

    row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet({p_sql})").fetchone()[0])
    if row_count == 0:
        raise ValueError(f"[{model_key}] Empty dataset exported for '{table_name}'")

    fields = list(spec.features) + [spec.target]
    errors: list[str] = []
    for field_spec in fields:
        name = field_spec.name
        if name not in col_types:
            errors.append(f"Missing column '{name}' in {table_name}")
            continue
        col_type = col_types[name].split("(")[0]
        if field_spec.dtype == "int" and col_type not in int_types:
            errors.append(f"Column '{name}' expected int type, got {col_type}")
            continue
        if field_spec.dtype == "float" and col_type not in float_types:
            errors.append(f"Column '{name}' expected float type, got {col_type}")
            continue
        if field_spec.dtype == "str" and "VARCHAR" not in col_type:
            errors.append(f"Column '{name}' expected VARCHAR, got {col_type}")
            continue

        if field_spec.dtype in ("int", "float"):
            checks = [
                f"SUM(CASE WHEN \"{name}\" IS NULL THEN 1 ELSE 0 END)",
                f"SUM(CASE WHEN isnan(CAST(\"{name}\" AS DOUBLE)) OR isinf(CAST(\"{name}\" AS DOUBLE)) THEN 1 ELSE 0 END)",
            ]
            if field_spec.min_value is not None:
                checks.append(
                    f"SUM(CASE WHEN \"{name}\" < {float(field_spec.min_value)} THEN 1 ELSE 0 END)"
                )
            else:
                checks.append("0")
            if field_spec.max_value is not None:
                checks.append(
                    f"SUM(CASE WHEN \"{name}\" > {float(field_spec.max_value)} THEN 1 ELSE 0 END)"
                )
            else:
                checks.append("0")
            n_null, n_nonfinite, n_below, n_above = con.execute(
                f"SELECT {', '.join(checks)} FROM read_parquet({p_sql})"
            ).fetchone()
            if n_null or n_nonfinite:
                errors.append(f"Column '{name}' has {n_null} nulls and {n_nonfinite} NaN/Inf values")
            if n_below:
                errors.append(f"Column '{name}' has {n_below} values below min_value={field_spec.min_value}")
            if n_above:
                errors.append(f"Column '{name}' has {n_above} values above max_value={field_spec.max_value}")

    if spec.duration_col:
        dcol = spec.duration_col
        if dcol not in col_types:
            errors.append(f"Missing duration column '{dcol}' in {table_name}")
        else:
            n_bad = con.execute(
                f"SELECT SUM(CASE WHEN \"{dcol}\" IS NULL OR isnan(CAST(\"{dcol}\" AS DOUBLE)) "
                f"OR isinf(CAST(\"{dcol}\" AS DOUBLE)) OR \"{dcol}\" < 0.0 THEN 1 ELSE 0 END) "
                f"FROM read_parquet({p_sql})"
            ).fetchone()[0]
            if n_bad:
                errors.append(f"Duration column '{dcol}' has {n_bad} invalid/non-finite/negative values")

    if errors:
        raise ValueError(f"Schema validation failed for '{table_name}' ({model_key}): {errors[:10]}")


def _export_split_parquet(
    con: Any,
    source_table: str,
    columns_sql: str,
    order_by_sql: str,
    out_dir: Path,
    train_name: str,
    eval_name: str,
    output_paths: dict[str, str],
) -> None:
    total = int(con.execute(f"SELECT COUNT(*) FROM {source_table}").fetchone()[0])
    if total == 0:
        return
    if total == 1:
        split_idx = 1
        eval_filter = "rn = 0"
    else:
        split_idx = max(1, int(total * 0.8))
        eval_filter = f"rn >= {split_idx}"

    train_path = out_dir / f"{train_name}.parquet"
    eval_path = out_dir / f"{eval_name}.parquet"

    con.execute(
        f"""
        COPY (
            SELECT {columns_sql}
            FROM (
                SELECT *, ROW_NUMBER() OVER (ORDER BY {order_by_sql}) - 1 AS rn
                FROM {source_table}
            )
            WHERE rn < {split_idx}
            ORDER BY rn
        ) TO {_sql_path(train_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT {columns_sql}
            FROM (
                SELECT *, ROW_NUMBER() OVER (ORDER BY {order_by_sql}) - 1 AS rn
                FROM {source_table}
            )
            WHERE {eval_filter}
            ORDER BY rn
        ) TO {_sql_path(eval_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    output_paths[train_name] = str(train_path)
    output_paths[eval_name] = str(eval_path)


def _export_churn_split_parquet(
    con: Any,
    source_table: str,
    columns_sql: str,
    out_dir: Path,
    output_paths: dict[str, str],
) -> None:
    total = int(con.execute(f"SELECT COUNT(*) FROM {source_table}").fetchone()[0])
    if total == 0:
        return

    n_pos = int(con.execute(f"SELECT COUNT(*) FROM {source_table} WHERE churned_30d = 1").fetchone()[0])
    n_neg = int(con.execute(f"SELECT COUNT(*) FROM {source_table} WHERE churned_30d = 0").fetchone()[0])

    train_path = out_dir / "churn_train.parquet"
    eval_path = out_dir / "churn_eval.parquet"

    if n_pos > 0 and n_neg > 0:
        pos_split = 1 if n_pos == 1 else max(1, int(n_pos * 0.8))
        neg_split = 1 if n_neg == 1 else max(1, int(n_neg * 0.8))
        pos_eval = "rn_grp = 0" if n_pos == 1 else f"rn_grp >= {pos_split}"
        neg_eval = "rn_grp = 0" if n_neg == 1 else f"rn_grp >= {neg_split}"

        base_cte = f"""
        WITH ranked AS (
            SELECT
                *,
                md5('churn-' || CAST(user_id AS VARCHAR)) AS churn_hash,
                ROW_NUMBER() OVER (
                    PARTITION BY churned_30d
                    ORDER BY md5('churn-' || CAST(user_id AS VARCHAR)) ASC, user_id ASC
                ) - 1 AS rn_grp
            FROM {source_table}
        )
        """
        train_where = (
            f"(churned_30d = 1 AND rn_grp < {pos_split}) OR "
            f"(churned_30d = 0 AND rn_grp < {neg_split})"
        )
        eval_where = (
            f"(churned_30d = 1 AND {pos_eval}) OR "
            f"(churned_30d = 0 AND {neg_eval})"
        )
        con.execute(
            f"COPY ({base_cte} SELECT {columns_sql} FROM ranked WHERE {train_where} "
            f"ORDER BY churn_hash ASC, user_id ASC) "
            f"TO {_sql_path(train_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"COPY ({base_cte} SELECT {columns_sql} FROM ranked WHERE {eval_where} "
            f"ORDER BY churn_hash ASC, user_id ASC) "
            f"TO {_sql_path(eval_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    else:
        split_idx = 1 if total == 1 else max(1, int(total * 0.8))
        eval_filter = "rn = 0" if total == 1 else f"rn >= {split_idx}"
        base_cte = f"""
        WITH ranked AS (
            SELECT
                *,
                md5('churn-' || CAST(user_id AS VARCHAR)) AS churn_hash,
                ROW_NUMBER() OVER (
                    ORDER BY md5('churn-' || CAST(user_id AS VARCHAR)) ASC, user_id ASC
                ) - 1 AS rn
            FROM {source_table}
        )
        """
        con.execute(
            f"COPY ({base_cte} SELECT {columns_sql} FROM ranked WHERE rn < {split_idx} "
            f"ORDER BY churn_hash ASC, user_id ASC) "
            f"TO {_sql_path(train_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"COPY ({base_cte} SELECT {columns_sql} FROM ranked WHERE {eval_filter} "
            f"ORDER BY churn_hash ASC, user_id ASC) "
            f"TO {_sql_path(eval_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    output_paths["churn_train"] = str(train_path)
    output_paths["churn_eval"] = str(eval_path)


def process_rees46_duckdb(
    rees46_dir: str | Path,
    output_dir: str | Path,
    max_rows_per_file: int | None = None,
    schema_path: str | Path | None = "configs/feature_schema.yaml",
    right_censor_days: int | None = None,
    memory_limit: str | None = None,
    threads: int | None = None,
) -> dict[str, str]:
    """Process REES46 CSV files out-of-core via DuckDB into ZSTD-compressed Parquet tables."""
    import duckdb  # type: ignore[import-not-found]

    folder = Path(rees46_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No REES46 CSV files found in {folder}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="_duckdb_tmp_", dir=out_dir))
    spill_dir = tmp_dir / "spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_dir / "rees46.duckdb"
    effective_memory = memory_limit or os.getenv("DUCKDB_MEMORY_LIMIT", "8GB")

    con: Any = None
    output_paths: dict[str, str] = {}
    try:
        con = duckdb.connect(str(db_path))
        con.execute("SET TimeZone = 'UTC'")
        con.execute(f"SET memory_limit = {_sql_quote(effective_memory)}")
        con.execute(f"SET temp_directory = {_sql_path(spill_dir)}")
        con.execute("SET preserve_insertion_order = false")
        if threads is not None:
            con.execute(f"SET threads = {int(threads)}")

        csv_source_sql = _build_csv_source_sql(csv_files, max_rows_per_file)

        # Stage 1: Clean & normalize raw events once into DuckDB table
        con.execute(
            f"""
            CREATE TABLE events AS
            WITH raw AS (
                {csv_source_sql}
            ),
            parsed AS (
                SELECT
                    TRY_CAST(
                        CASE
                            WHEN RIGHT(TRIM(COALESCE(event_time, '')), 4) = ' UTC'
                                THEN LEFT(TRIM(event_time), LENGTH(TRIM(event_time)) - 4)
                            ELSE TRIM(COALESCE(event_time, ''))
                        END
                        AS TIMESTAMPTZ
                    ) AS ts,
                    TRIM(COALESCE(event_type, '')) AS event_type,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(product_id, ''))) IN ('', 'nan', 'true', 'false')
                            THEN NULL
                        ELSE COALESCE(
                            TRY_CAST(TRIM(product_id) AS BIGINT),
                            TRY_CAST(TRY_CAST(TRIM(product_id) AS DOUBLE) AS BIGINT)
                        )
                    END AS product_id,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(category_code, ''))) IN ('', 'nan')
                            THEN ''
                        ELSE TRIM(category_code)
                    END AS cat_code,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(brand, ''))) IN ('', 'nan')
                            THEN ''
                        ELSE TRIM(brand)
                    END AS brand,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(price, ''))) IN ('', 'nan', 'true', 'false')
                            THEN 0.0
                        ELSE CASE
                            WHEN TRY_CAST(TRIM(price) AS DOUBLE) IS NULL
                              OR isnan(TRY_CAST(TRIM(price) AS DOUBLE))
                              OR isinf(TRY_CAST(TRIM(price) AS DOUBLE))
                                THEN 0.0
                            ELSE GREATEST(0.0, TRY_CAST(TRIM(price) AS DOUBLE))
                        END
                    END AS price,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(user_id, ''))) IN ('', 'nan', 'true', 'false')
                            THEN NULL
                        ELSE COALESCE(
                            TRY_CAST(TRIM(user_id) AS BIGINT),
                            TRY_CAST(TRY_CAST(TRIM(user_id) AS DOUBLE) AS BIGINT)
                        )
                    END AS user_id,
                    CASE
                        WHEN LOWER(TRIM(COALESCE(user_session, ''))) IN ('', 'nan')
                            THEN NULL
                        ELSE TRIM(user_session)
                    END AS session_raw
                FROM raw
            )
            SELECT
                ts,
                CAST(FLOOR(EPOCH(ts) / 3600.0) AS BIGINT) AS hour_bucket,
                strftime(ts, '%Y-%m-%d') AS event_date,
                event_type,
                product_id,
                cat_code,
                CASE WHEN cat_code = '' THEN 'unknown' ELSE SPLIT_PART(cat_code, '.', 1) END AS cat_main,
                brand,
                price,
                user_id,
                COALESCE(session_raw, 'anon-' || CAST(user_id AS VARCHAR)) AS user_session
            FROM parsed
            WHERE ts IS NOT NULL AND user_id IS NOT NULL
            """
        )

        min_max_row = con.execute(
            "SELECT EPOCH(MIN(ts)), EPOCH(MAX(ts)) FROM events"
        ).fetchone()
        if min_max_row is None or min_max_row[0] is None or min_max_row[1] is None:
            raise ValueError("REES46 CSV files contained zero valid event rows")

        min_ts = datetime.fromtimestamp(float(min_max_row[0]), tz=timezone.utc)
        max_ts = datetime.fromtimestamp(float(min_max_row[1]), tz=timezone.utc)
        total_span_sec = max(3600.0, (max_ts - min_ts).total_seconds())
        span_days = total_span_sec / 86400.0

        if right_censor_days is None:
            effective_censor_days = 7 if span_days >= 14.0 else 0
        else:
            effective_censor_days = max(0, right_censor_days)
        intent_censor_ts = max_ts - timedelta(days=effective_censor_days)

        if span_days >= 45.0:
            churn_horizon_days = 30.0
            cutoff_ts = max_ts - timedelta(days=30)
        elif span_days >= 21.0:
            churn_horizon_days = 14.0
            cutoff_ts = max_ts - timedelta(days=14)
        else:
            cutoff_ts = min_ts + timedelta(seconds=total_span_sec * 0.55)
            churn_horizon_days = max(1.0, (max_ts - cutoff_ts).total_seconds() / 86400.0)

        midpoint_prior_ts = min_ts + (cutoff_ts - min_ts) * 0.5
        recent_3d_ts = cutoff_ts - timedelta(days=3)
        churn_horizon_ts = cutoff_ts + timedelta(days=churn_horizon_days)
        cutoff_bucket = int(cutoff_ts.timestamp() // 3600)

        # Stage 2: Hourly geometric-mean category reference prices (strictly price > 0)
        con.execute(
            """
            CREATE TABLE hourly_cat_prices AS
            SELECT
                hour_bucket,
                cat_main,
                SUM(LN(price)) AS sum_log,
                CAST(COUNT(*) AS DOUBLE) AS cnt
            FROM events
            WHERE price > 0.0
            GROUP BY hour_bucket, cat_main
            """
        )
        con.execute(
            """
            CREATE TABLE cat_ref_by_hour AS
            SELECT
                hour_bucket,
                cat_main,
                GREATEST(
                    1.0,
                    EXP(
                        SUM(sum_log) OVER (
                            PARTITION BY cat_main ORDER BY hour_bucket
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                        )
                        / SUM(cnt) OVER (
                            PARTITION BY cat_main ORDER BY hour_bucket
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                        )
                    )
                ) AS cat_ref_price
            FROM hourly_cat_prices
            """
        )
        con.execute(
            """
            CREATE TABLE global_ref_by_hour AS
            SELECT
                hour_bucket,
                GREATEST(
                    1.0,
                    EXP(
                        SUM(sum_log) OVER (
                            ORDER BY hour_bucket
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                        )
                        / SUM(cnt) OVER (
                            ORDER BY hour_bucket
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                        )
                    )
                ) AS global_ref_price
            FROM (
                SELECT hour_bucket, SUM(sum_log) AS sum_log, SUM(cnt) AS cnt
                FROM hourly_cat_prices
                GROUP BY hour_bucket
            )
            """
        )

        churn_global_row = con.execute(
            """
            SELECT SUM(sum_log), SUM(cnt)
            FROM hourly_cat_prices
            WHERE hour_bucket <= ?
            """,
            [cutoff_bucket],
        ).fetchone()
        if churn_global_row and churn_global_row[1] and float(churn_global_row[1]) > 0.0:
            import math

            churn_global_ref = max(
                1.0, math.exp(float(churn_global_row[0]) / float(churn_global_row[1]))
            )
        else:
            churn_global_ref = 100.0

        con.execute(
            f"""
            CREATE TABLE churn_cat_refs AS
            SELECT
                cat_main,
                GREATEST(1.0, EXP(SUM(sum_log) / SUM(cnt))) AS cat_ref_price
            FROM hourly_cat_prices
            WHERE hour_bucket <= {cutoff_bucket}
            GROUP BY cat_main
            """
        )

        # Stage 3: Session-level rollups
        con.execute(
            """
            CREATE TABLE sessions AS
            SELECT
                user_id,
                user_session,
                MIN(ts) AS start_time,
                MAX(ts) AS end_time,
                CAST(EXTRACT(HOUR FROM MIN(ts)) AS BIGINT) AS start_hour,
                CAST(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS BIGINT) AS views_count,
                CAST(SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS BIGINT) AS carts_count,
                CAST(SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS BIGINT) AS removes_count,
                CAST(SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS BIGINT) AS purchases_count,
                CAST(COUNT(*) AS BIGINT) AS total_events,
                CAST(COUNT(DISTINCT CASE WHEN cat_code <> '' THEN cat_main ELSE NULL END) AS BIGINT) AS categories_count,
                CAST(COUNT(DISTINCT NULLIF(brand, '')) AS BIGINT) AS brands_count,
                CAST(GREATEST(1, COUNT(DISTINCT product_id)) AS BIGINT) AS unique_products,
                MAX(CASE WHEN (cat_code <> '' AND cat_main = 'electronics') OR (event_type = 'cart' AND cat_main = 'electronics') THEN 1 ELSE 0 END) AS is_electronics,
                ROUND(COALESCE(SUM(CASE WHEN event_type = 'cart' THEN price ELSE 0.0 END), 0.0), 2) AS cart_total_value,
                ROUND(COALESCE(MAX(CASE WHEN event_type = 'cart' THEN price ELSE NULL END), 0.0), 2) AS cart_max_price,
                COALESCE(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 0.0) AS purchase_spend
            FROM events
            GROUP BY user_id, user_session
            """
        )

        # Primary cart category per abandoned session
        con.execute(
            """
            CREATE TABLE session_prim_cart_cat AS
            SELECT user_id, user_session, cat_main AS prim_cart_cat
            FROM (
                SELECT
                    user_id,
                    user_session,
                    cat_main,
                    ROW_NUMBER() OVER (
                        PARTITION BY user_id, user_session
                        ORDER BY COUNT(*) DESC, cat_main ASC
                    ) AS rn
                FROM events
                WHERE event_type = 'cart'
                GROUP BY user_id, user_session, cat_main
            )
            WHERE rn = 1
            """
        )

        # Distinct user purchase timestamps for 7-day post-abandonment recovery target
        con.execute(
            """
            CREATE TABLE user_purchases AS
            SELECT DISTINCT user_id, ts
            FROM events
            WHERE event_type = 'purchase'
            """
        )

        # Stage 4: Leakage-free prior-session window features (including 24 hourly counters)
        hour_cols = [f"prior_h_{h}" for h in range(24)]
        hour_window_sql = ",\n                ".join(
            f"SUM(CASE WHEN start_hour = {h} THEN 1 ELSE 0 END) OVER w_prior AS prior_h_{h}"
            for h in range(24)
        )
        con.execute(
            f"""
            CREATE TABLE session_seq AS
            SELECT
                *,
                MIN(start_time) OVER (PARTITION BY user_id) AS first_seen,
                CAST(COALESCE(COUNT(*) OVER w_prior, 0) AS BIGINT) AS prior_sessions,
                CAST(COALESCE(SUM(views_count) OVER w_prior, 0) AS BIGINT) AS prior_views,
                CAST(COALESCE(SUM(CASE WHEN purchases_count > 0 THEN 1 ELSE 0 END) OVER w_prior, 0) AS BIGINT) AS prior_purchases,
                COALESCE(SUM(purchase_spend) OVER w_prior, 0.0) AS prior_spend,
                LEAD(start_time) OVER (
                    PARTITION BY user_id ORDER BY start_time ASC, user_session ASC
                ) AS next_start_time,
                {hour_window_sql}
            FROM sessions
            WINDOW w_prior AS (
                PARTITION BY user_id ORDER BY start_time ASC, user_session ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            )
            """
        )

        pref_hour_expr = _build_preferred_hour_expr(
            hour_cols, "CAST(EXTRACT(HOUR FROM a.end_time) AS BIGINT)"
        )

        # Stage 5: Intent & Survival Timing tables
        con.execute(
            f"""
            CREATE TABLE intent_all AS
            WITH abandoned AS (
                SELECT
                    s.*,
                    CAST(FLOOR(EPOCH(s.end_time) / 3600.0) AS BIGINT) AS abandon_bucket,
                    COALESCE(pc.prim_cart_cat, 'unknown') AS prim_cart_cat
                FROM session_seq s
                LEFT JOIN session_prim_cart_cat pc
                    USING (user_id, user_session)
                WHERE s.carts_count >= 1
                  AND s.purchases_count = 0
                  AND s.end_time <= {_ts_literal(intent_censor_ts)}
            ),
            with_refs AS (
                SELECT
                    a.*,
                    cr.cat_ref_price,
                    gr.global_ref_price
                FROM abandoned a
                ASOF LEFT JOIN cat_ref_by_hour cr
                    ON a.prim_cart_cat = cr.cat_main
                   AND a.abandon_bucket >= cr.hour_bucket
                ASOF LEFT JOIN global_ref_by_hour gr
                    ON a.abandon_bucket >= gr.hour_bucket
            )
            SELECT
                CAST(a.user_id AS BIGINT) AS user_id,
                CAST(a.user_session AS VARCHAR) AS user_session,
                CAST(strftime(a.end_time, '%Y-%m-%dT%H:%M:%S+00:00') AS VARCHAR) AS cart_abandon_time,
                CAST(ROUND(GREATEST(0.0, EPOCH(a.end_time - a.start_time)), 1) AS DOUBLE) AS session_duration_sec,
                CAST(a.views_count AS BIGINT) AS session_views_count,
                CAST(a.categories_count AS BIGINT) AS session_categories_count,
                CAST(a.brands_count AS BIGINT) AS session_brands_count,
                CAST(a.unique_products AS BIGINT) AS session_unique_products,
                CAST(ROUND(CAST(a.views_count AS DOUBLE) / GREATEST(a.unique_products, 1), 4) AS DOUBLE) AS views_per_unique_product,
                CAST(a.carts_count AS BIGINT) AS cart_items_count,
                CAST(a.cart_total_value AS DOUBLE) AS cart_total_value,
                CAST(ROUND(a.cart_total_value / GREATEST(a.carts_count, 1), 2) AS DOUBLE) AS cart_avg_price,
                CAST(a.cart_max_price AS DOUBLE) AS cart_max_price,
                CAST(a.is_electronics AS BIGINT) AS is_electronics,
                CAST(
                    ROUND(
                        ROUND(a.cart_total_value / GREATEST(a.carts_count, 1), 2)
                        / GREATEST(COALESCE(a.cat_ref_price, a.global_ref_price, 100.0), 1.0),
                        4
                    ) AS DOUBLE
                ) AS cart_price_vs_cat_median,
                CAST(a.prior_sessions AS BIGINT) AS prior_sessions_count,
                CAST(a.prior_views AS BIGINT) AS prior_views_count,
                CAST(a.prior_purchases AS BIGINT) AS prior_purchases_count,
                CAST(ROUND(a.prior_spend, 2) AS DOUBLE) AS prior_total_spend,
                CAST(
                    CASE
                        WHEN a.prior_sessions > 0
                            THEN ROUND(LEAST(1.0, CAST(a.prior_purchases AS DOUBLE) / a.prior_sessions), 4)
                        ELSE 0.0
                    END AS DOUBLE
                ) AS prior_conversion_rate,
                CAST(ROUND(GREATEST(0.0, EPOCH(a.end_time - a.first_seen) / 86400.0), 3) AS DOUBLE) AS days_since_first_seen,
                CAST(EXTRACT(HOUR FROM a.end_time) AS BIGINT) AS event_hour,
                CAST(EXTRACT(ISODOW FROM a.end_time) - 1 AS BIGINT) AS day_of_week,
                CAST(CASE WHEN EXTRACT(ISODOW FROM a.end_time) - 1 >= 5 THEN 1 ELSE 0 END AS BIGINT) AS is_weekend,
                CAST(
                    CASE
                        WHEN EXISTS (
                            SELECT 1
                            FROM user_purchases p
                            WHERE p.user_id = a.user_id
                              AND p.ts > a.end_time
                              AND p.ts <= a.end_time + INTERVAL '7 days'
                        ) THEN 1
                        ELSE 0
                    END AS BIGINT
                ) AS purchased_within_7d
            FROM with_refs a
            """
        )

        con.execute(
            f"""
            CREATE TABLE timing_all AS
            SELECT
                CAST(a.user_id AS BIGINT) AS user_id,
                CAST(a.user_session AS VARCHAR) AS user_session,
                CAST(strftime(a.end_time, '%Y-%m-%dT%H:%M:%S+00:00') AS VARCHAR) AS cart_abandon_time,
                CAST(
                    CASE
                        WHEN a.next_start_time IS NOT NULL THEN
                            CASE
                                WHEN GREATEST(0.1, EPOCH(a.next_start_time - a.end_time) / 3600.0) <= 168.0
                                    THEN ROUND(GREATEST(0.1, EPOCH(a.next_start_time - a.end_time) / 3600.0), 2)
                                ELSE 168.0
                            END
                        ELSE
                            ROUND(LEAST(168.0, GREATEST(0.5, EPOCH({_ts_literal(max_ts)} - a.end_time) / 3600.0)), 2)
                    END AS DOUBLE
                ) AS hours_until_return,
                CAST(EXTRACT(HOUR FROM a.end_time) AS BIGINT) AS abandon_hour,
                CAST(EXTRACT(ISODOW FROM a.end_time) - 1 AS BIGINT) AS abandon_day_of_week,
                CAST(CASE WHEN EXTRACT(ISODOW FROM a.end_time) - 1 >= 5 THEN 1 ELSE 0 END AS BIGINT) AS is_weekend,
                CAST(a.cart_total_value AS DOUBLE) AS cart_total_value,
                CAST(a.prior_sessions AS BIGINT) AS prior_sessions_count,
                CAST({pref_hour_expr} AS BIGINT) AS preferred_active_hour,
                CAST(
                    CASE
                        WHEN a.next_start_time IS NOT NULL
                         AND GREATEST(0.1, EPOCH(a.next_start_time - a.end_time) / 3600.0) <= 168.0
                            THEN 1
                        ELSE 0
                    END AS BIGINT
                ) AS event_returned
            FROM session_seq a
            WHERE a.carts_count >= 1
              AND a.purchases_count = 0
              AND a.end_time <= {_ts_literal(intent_censor_ts)}
            """
        )

        # Stage 6: Churn table anchored at adaptive cutoff_ts
        con.execute(
            f"""
            CREATE TABLE hist_sessions AS
            SELECT * FROM sessions
            WHERE end_time <= {_ts_literal(cutoff_ts)}
            """
        )
        con.execute(
            f"""
            CREATE TABLE future_active_users AS
            SELECT DISTINCT user_id
            FROM sessions
            WHERE start_time > {_ts_literal(cutoff_ts)}
              AND start_time <= {_ts_literal(churn_horizon_ts)}
            """
        )
        con.execute(
            """
            CREATE TABLE churn_user_events AS
            SELECT
                e.user_id,
                CAST(GREATEST(1, COUNT(DISTINCT e.product_id)) AS BIGINT) AS unique_products,
                CAST(GREATEST(1, COUNT(DISTINCT e.cat_main)) AS BIGINT) AS unique_categories,
                CAST(COUNT(DISTINCT NULLIF(e.brand, '')) AS BIGINT) AS unique_brands,
                CAST(GREATEST(1, COUNT(DISTINCT e.event_date)) AS BIGINT) AS active_days,
                AVG(CASE WHEN e.price > 0.0 THEN e.price ELSE NULL END) AS mean_price,
                ROUND(COALESCE(STDDEV_SAMP(CASE WHEN e.price > 0.0 THEN e.price ELSE NULL END), 0.0), 4) AS std_price
            FROM events e
            INNER JOIN hist_sessions hs
                ON e.user_id = hs.user_id AND e.user_session = hs.user_session
            GROUP BY e.user_id
            """
        )
        con.execute(
            """
            CREATE TABLE churn_prim_cat AS
            SELECT user_id, cat_main AS prim_cat
            FROM (
                SELECT
                    e.user_id,
                    e.cat_main,
                    ROW_NUMBER() OVER (
                        PARTITION BY e.user_id
                        ORDER BY COUNT(*) DESC, e.cat_main ASC
                    ) AS rn
                FROM events e
                INNER JOIN hist_sessions hs
                    ON e.user_id = hs.user_id AND e.user_session = hs.user_session
                GROUP BY e.user_id, e.cat_main
            )
            WHERE rn = 1
            """
        )
        con.execute(
            f"""
            CREATE TABLE churn_all AS
            WITH sess_agg AS (
                SELECT
                    user_id,
                    MIN(start_time) AS first_visit,
                    MAX(end_time) AS last_visit,
                    CAST(COUNT(*) AS BIGINT) AS sessions_count,
                    CAST(SUM(total_events) AS BIGINT) AS events_count,
                    CAST(SUM(views_count) AS BIGINT) AS views_count,
                    ROUND(SUM(purchase_spend), 2) AS total_spend,
                    CAST(SUM(CASE WHEN purchases_count > 0 THEN 1 ELSE 0 END) AS BIGINT) AS order_sessions,
                    CAST(SUM(CASE WHEN carts_count > 0 THEN 1 ELSE 0 END) AS BIGINT) AS cart_sess_n,
                    CAST(SUM(CASE WHEN carts_count > 0 AND purchases_count = 0 THEN 1 ELSE 0 END) AS BIGINT) AS abandoned_sess_n,
                    CAST(SUM(CASE WHEN end_time <= {_ts_literal(midpoint_prior_ts)} THEN total_events ELSE 0 END) AS BIGINT) AS early_events,
                    CAST(SUM(CASE WHEN end_time > {_ts_literal(midpoint_prior_ts)} THEN total_events ELSE 0 END) AS BIGINT) AS recent_events,
                    CAST(SUM(CASE WHEN end_time > {_ts_literal(recent_3d_ts)} THEN total_events ELSE 0 END) AS BIGINT) AS events_last_3d,
                    SUM(GREATEST(0.0, EPOCH(end_time - start_time))) AS total_dur_sec
                FROM hist_sessions
                GROUP BY user_id
            )
            SELECT
                CAST(s.user_id AS BIGINT) AS user_id,
                CAST({_sql_quote(_as_utc(cutoff_ts).isoformat())} AS VARCHAR) AS cutoff_time,
                CAST(ROUND(GREATEST(0.0, EPOCH({_ts_literal(cutoff_ts)} - s.last_visit) / 86400.0), 3) AS DOUBLE) AS recency_days,
                CAST(s.sessions_count AS BIGINT) AS sessions_count_30d,
                CAST(s.events_count AS BIGINT) AS events_count_30d,
                CAST(s.total_spend AS DOUBLE) AS total_spend_30d,
                CAST(CASE WHEN s.order_sessions > 0 THEN ROUND(s.total_spend / s.order_sessions, 2) ELSE 0.0 END AS DOUBLE) AS avg_order_value,
                CAST(ROUND(CAST(s.events_count AS DOUBLE) / GREATEST(s.sessions_count, 1), 2) AS DOUBLE) AS pages_per_session,
                CAST(CASE WHEN s.cart_sess_n > 0 THEN ROUND(CAST(s.abandoned_sess_n AS DOUBLE) / s.cart_sess_n, 4) ELSE 0.0 END AS DOUBLE) AS cart_abandon_rate,
                CAST(ROUND((CAST(s.recent_events AS DOUBLE) + 1.0) / (CAST(s.early_events AS DOUBLE) + 1.0), 4) AS DOUBLE) AS activity_trend_ratio,
                CAST(ROUND(GREATEST(0.0, EPOCH(s.last_visit - s.first_visit) / 86400.0), 3) AS DOUBLE) AS active_span_days,
                CAST(ue.active_days AS BIGINT) AS active_days,
                CAST(ue.unique_products AS BIGINT) AS unique_products,
                CAST(ue.unique_categories AS BIGINT) AS unique_categories,
                CAST(ue.unique_brands AS BIGINT) AS unique_brands,
                CAST(ue.std_price AS DOUBLE) AS std_price_viewed,
                CAST(
                    CASE
                        WHEN ue.mean_price IS NULL THEN 1.0
                        ELSE ROUND(ue.mean_price / GREATEST(COALESCE(cr.cat_ref_price, {churn_global_ref}), 1.0), 4)
                    END AS DOUBLE
                ) AS price_vs_cat_median,
                CAST(ROUND(s.total_dur_sec / GREATEST(s.sessions_count, 1), 2) AS DOUBLE) AS avg_session_dur_sec,
                CAST(ROUND(CAST(s.views_count AS DOUBLE) / GREATEST(ue.unique_products, 1), 4) AS DOUBLE) AS views_per_unique_product,
                CAST(
                    ROUND(
                        LEAST(
                            1.0,
                            GREATEST(
                                0.0,
                                ROUND(GREATEST(0.0, EPOCH({_ts_literal(cutoff_ts)} - s.last_visit) / 86400.0), 3)
                                / (GREATEST(0.0, EPOCH({_ts_literal(cutoff_ts)} - s.first_visit) / 86400.0) + 1.0)
                            )
                        ),
                        4
                    ) AS DOUBLE
                ) AS recency_to_tenure_ratio,
                CAST(ROUND(LEAST(1.0, GREATEST(0.0, CAST(s.events_last_3d AS DOUBLE) / GREATEST(s.events_count, 1))), 4) AS DOUBLE) AS momentum_3d_ratio,
                CAST(CASE WHEN f.user_id IS NULL THEN 1 ELSE 0 END AS BIGINT) AS churned_30d
            FROM sess_agg s
            INNER JOIN churn_user_events ue USING (user_id)
            LEFT JOIN churn_prim_cat pc USING (user_id)
            LEFT JOIN churn_cat_refs cr ON pc.prim_cat = cr.cat_main
            LEFT JOIN future_active_users f USING (user_id)
            """
        )

        # Stage 7: Export deterministic 80/20 splits as ZSTD Parquet
        intent_cols = ", ".join(
            [
                "user_id",
                "user_session",
                "cart_abandon_time",
                "session_duration_sec",
                "session_views_count",
                "session_categories_count",
                "session_brands_count",
                "session_unique_products",
                "views_per_unique_product",
                "cart_items_count",
                "cart_total_value",
                "cart_avg_price",
                "cart_max_price",
                "is_electronics",
                "cart_price_vs_cat_median",
                "prior_sessions_count",
                "prior_views_count",
                "prior_purchases_count",
                "prior_total_spend",
                "prior_conversion_rate",
                "days_since_first_seen",
                "event_hour",
                "day_of_week",
                "is_weekend",
                "purchased_within_7d",
            ]
        )
        timing_cols = ", ".join(
            [
                "user_id",
                "user_session",
                "cart_abandon_time",
                "hours_until_return",
                "abandon_hour",
                "abandon_day_of_week",
                "is_weekend",
                "cart_total_value",
                "prior_sessions_count",
                "preferred_active_hour",
                "event_returned",
            ]
        )
        churn_cols = ", ".join(
            [
                "user_id",
                "cutoff_time",
                "recency_days",
                "sessions_count_30d",
                "events_count_30d",
                "total_spend_30d",
                "avg_order_value",
                "pages_per_session",
                "cart_abandon_rate",
                "activity_trend_ratio",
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
                "churned_30d",
            ]
        )

        _export_split_parquet(
            con,
            source_table="intent_all",
            columns_sql=intent_cols,
            order_by_sql="cart_abandon_time ASC, user_id ASC, user_session ASC",
            out_dir=out_dir,
            train_name="intent_train",
            eval_name="intent_eval",
            output_paths=output_paths,
        )
        _export_split_parquet(
            con,
            source_table="timing_all",
            columns_sql=timing_cols,
            order_by_sql="cart_abandon_time ASC, user_id ASC, user_session ASC",
            out_dir=out_dir,
            train_name="timing_train",
            eval_name="timing_eval",
            output_paths=output_paths,
        )
        _export_churn_split_parquet(
            con,
            source_table="churn_all",
            columns_sql=churn_cols,
            out_dir=out_dir,
            output_paths=output_paths,
        )

        if schema_path is not None:
            registry = FeatureSchemaRegistry.from_yaml(schema_path)
            for table_name, out_path_str in output_paths.items():
                _validate_parquet_with_duckdb(
                    con,
                    table_name=table_name,
                    parquet_path=Path(out_path_str),
                    model_key=_TABLE_MODEL_MAP[table_name],
                    registry=registry,
                )
    finally:
        if con is not None:
            con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return output_paths
