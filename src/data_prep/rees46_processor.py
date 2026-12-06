"""Leakage-free REES46 clickstream processor for Intent, Churn, and Survival Timing models."""

from __future__ import annotations

import csv
import gc
import hashlib
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REES46_FIELDS = [
    "event_time",
    "event_type",
    "product_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]


def _clean_text(val: Any) -> str:
    """Convert raw CSV/pandas scalar to clean string, normalizing None/NaN/'nan' to ''."""
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    text = str(val).strip()
    if text.lower() == "nan":
        return ""
    return text


def _parse_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _parse_price(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    if isinstance(val, float) and math.isnan(val):
        return 0.0
    text = str(val).strip()
    if not text or text.lower() == "nan":
        return 0.0
    try:
        parsed = float(text)
        return 0.0 if math.isnan(parsed) else max(0.0, parsed)
    except (TypeError, ValueError):
        return 0.0


def parse_rees46_timestamp(raw: Any) -> datetime:
    """Parse 'YYYY-MM-DD HH:MM:SS UTC' (or ISO timestamp) into a timezone-aware UTC datetime."""
    cleaned = _clean_text(raw)
    if not cleaned:
        raise ValueError(f"Invalid empty REES46 timestamp: {raw!r}")
    if cleaned.endswith(" UTC"):
        cleaned = cleaned[:-4]
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.strptime(cleaned, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


@dataclass
class SessionSummary:
    """Aggregated statistics for a single user_session."""

    user_id: int
    user_session: str
    start_time: datetime
    end_time: datetime
    views_count: int = 0
    carts_count: int = 0
    removes_count: int = 0
    purchases_count: int = 0
    total_events: int = 0
    categories: set[str] = field(default_factory=set)
    category_counts: Counter[str] = field(default_factory=Counter)
    cart_categories: Counter[str] = field(default_factory=Counter)
    brands: set[str] = field(default_factory=set)
    products: set[int] = field(default_factory=set)
    active_dates: set[str] = field(default_factory=set)
    event_prices: list[float] = field(default_factory=list)
    cart_prices: list[float] = field(default_factory=list)
    purchase_spend: float = 0.0


def _split_train_eval(
    records: list[dict[str, Any]], eval_ratio: float = 0.2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic temporal/index split (80/20) preserving chronological order."""
    if len(records) <= 1:
        return records, records
    split_idx = max(1, int(len(records) * (1.0 - eval_ratio)))
    return records[:split_idx], records[split_idx:]


def _record_hourly_cat_price(
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] | None,
    ts: datetime,
    cat_main: str,
    price: float,
) -> None:
    if hourly_cat_log_prices is None or price <= 0.0:
        return
    hour_bucket = int(ts.timestamp() // 3600)
    key = (hour_bucket, cat_main)
    acc = hourly_cat_log_prices.get(key)
    log_p = math.log(price)
    if acc is None:
        hourly_cat_log_prices[key] = [log_p, 1.0]
    else:
        acc[0] += log_p
        acc[1] += 1.0


def _compute_category_ref_prices(
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] | None,
    limit_ts: datetime,
) -> tuple[dict[str, float], float]:
    """Compute leakage-free geometric-mean category reference prices strictly <= limit_ts."""
    if not hourly_cat_log_prices:
        return {}, 100.0

    limit_bucket = int(limit_ts.timestamp() // 3600)
    cat_sums: dict[str, float] = defaultdict(float)
    cat_cnts: dict[str, float] = defaultdict(float)
    tot_sum = 0.0
    tot_cnt = 0.0

    for (hour_bucket, cat_main), (sum_log, cnt) in hourly_cat_log_prices.items():
        if hour_bucket <= limit_bucket and cnt > 0.0:
            cat_sums[cat_main] += sum_log
            cat_cnts[cat_main] += cnt
            tot_sum += sum_log
            tot_cnt += cnt

    if tot_cnt <= 0.0:
        return {}, 100.0

    global_ref = max(1.0, math.exp(tot_sum / tot_cnt))
    cat_refs = {
        cat: max(1.0, math.exp(cat_sums[cat] / cat_cnts[cat]))
        for cat in cat_sums
        if cat_cnts[cat] > 0.0
    }
    return cat_refs, global_ref


def _serialize_hourly_prices(
    hourly_cat_log_prices: dict[tuple[int, str], list[float]],
) -> dict[str, list[float]]:
    return {f"{hb}|{cat}": vals for (hb, cat), vals in hourly_cat_log_prices.items()}


def _deserialize_hourly_prices(
    raw: dict[str, list[float]] | None,
) -> dict[tuple[int, str], list[float]]:
    out: dict[tuple[int, str], list[float]] = {}
    if not raw:
        return out
    for key_str, vals in raw.items():
        hb_str, cat = key_str.split("|", 1)
        out[(int(hb_str), cat)] = [float(vals[0]), float(vals[1])]
    return out


def _ingest_event_row(
    row: dict[str, Any],
    sessions_by_key: dict[tuple[int, str], SessionSummary],
    user_purchases: dict[int, list[datetime]],
    user_filter: set[int] | None = None,
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] | None = None,
) -> datetime | None:
    """Ingest a single clickstream row into session accumulators; returns parsed timestamp."""
    user_id = _parse_int(row.get("user_id"))
    if user_id is None:
        return None
    if user_filter is not None and user_id not in user_filter:
        return None

    try:
        ts = parse_rees46_timestamp(row.get("event_time"))
    except ValueError:
        return None

    session_raw = _clean_text(row.get("user_session"))
    session_id = session_raw if session_raw else f"anon-{user_id}"
    ev_type = _clean_text(row.get("event_type"))
    price = _parse_price(row.get("price"))
    cat_code = _clean_text(row.get("category_code"))
    cat_main = cat_code.split(".")[0] if cat_code else "unknown"
    brand = _clean_text(row.get("brand"))
    product_id = _parse_int(row.get("product_id"))

    key = (user_id, session_id)
    sess = sessions_by_key.get(key)
    if sess is None:
        sess = SessionSummary(
            user_id=user_id,
            user_session=session_id,
            start_time=ts,
            end_time=ts,
        )
        sessions_by_key[key] = sess
    else:
        if ts < sess.start_time:
            sess.start_time = ts
        if ts > sess.end_time:
            sess.end_time = ts

    sess.total_events += 1
    sess.active_dates.add(ts.strftime("%Y-%m-%d"))
    if cat_code:
        sess.categories.add(cat_main)
    sess.category_counts[cat_main] += 1
    if brand:
        sess.brands.add(brand)
    if product_id is not None:
        sess.products.add(product_id)
    if price > 0.0:
        sess.event_prices.append(price)
        _record_hourly_cat_price(hourly_cat_log_prices, ts, cat_main, price)

    if ev_type == "view":
        sess.views_count += 1
    elif ev_type == "cart":
        sess.carts_count += 1
        sess.cart_prices.append(price)
        sess.cart_categories[cat_main] += 1
    elif ev_type == "remove_from_cart":
        sess.removes_count += 1
    elif ev_type == "purchase":
        sess.purchases_count += 1
        sess.purchase_spend += price
        user_purchases.setdefault(user_id, []).append(ts)

    return ts


def _build_unsplit_feature_rows(
    sessions_by_key: dict[tuple[int, str], SessionSummary],
    user_purchases: dict[int, list[datetime]],
    min_ts: datetime,
    max_ts: datetime,
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] | None = None,
    right_censor_days: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build leakage-free Intent, Churn, and Survival Timing rows from aggregated sessions."""
    user_sessions: dict[int, list[SessionSummary]] = defaultdict(list)
    for sess in sessions_by_key.values():
        user_sessions[sess.user_id].append(sess)
    for uid in user_sessions:
        user_sessions[uid].sort(key=lambda s: s.start_time)
        if uid in user_purchases:
            user_purchases[uid].sort()

    total_span_sec = max(3600.0, (max_ts - min_ts).total_seconds())
    span_days = total_span_sec / 86400.0

    # Right-censoring for 7-day post-abandonment recovery target (avoids false negatives at end)
    if right_censor_days is None:
        effective_censor_days = 7 if span_days >= 14.0 else 0
    else:
        effective_censor_days = max(0, right_censor_days)
    intent_censor_ts = max_ts - timedelta(days=effective_censor_days)

    # Adaptive end-anchored churn cutoff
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

    # Leakage-free category reference prices at churn cutoff (and hourly bucket lookup for intent)
    churn_cat_refs, churn_global_ref = _compute_category_ref_prices(
        hourly_cat_log_prices, cutoff_ts
    )
    intent_cat_refs_cache: dict[int, tuple[dict[str, float], float]] = {}

    intent_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []

    for uid in sorted(user_sessions):
        sess_list = user_sessions[uid]
        first_seen = sess_list[0].start_time
        prior_sessions = 0
        prior_views = 0
        prior_purchases = 0
        prior_spend = 0.0
        prior_hour_counter: Counter[int] = Counter()

        for idx, sess in enumerate(sess_list):
            if sess.carts_count >= 1 and sess.purchases_count == 0 and sess.end_time <= intent_censor_ts:
                abandon_ts = sess.end_time
                window_7d = abandon_ts + timedelta(days=7)

                bought_in_7d = any(
                    abandon_ts < p_ts <= window_7d for p_ts in user_purchases.get(uid, [])
                )

                cart_total = round(sum(sess.cart_prices), 2)
                cart_count = len(sess.cart_prices)
                cart_avg = round(cart_total / max(cart_count, 1), 2)
                cart_max = round(max(sess.cart_prices) if sess.cart_prices else 0.0, 2)
                prior_conv = (
                    round(min(1.0, prior_purchases / prior_sessions), 4)
                    if prior_sessions > 0
                    else 0.0
                )
                days_since_first = round(
                    max(0.0, (abandon_ts - first_seen).total_seconds() / 86400.0), 3
                )
                duration_sec = round(
                    max(0.0, (sess.end_time - sess.start_time).total_seconds()), 1
                )
                dow = abandon_ts.weekday()
                is_wknd = 1 if dow >= 5 else 0

                unique_prods = max(1, len(sess.products))
                views_per_prod = round(sess.views_count / unique_prods, 4)

                if sess.cart_categories:
                    prim_cart_cat = sess.cart_categories.most_common(1)[0][0]
                elif sess.category_counts:
                    prim_cart_cat = sess.category_counts.most_common(1)[0][0]
                else:
                    prim_cart_cat = "unknown"

                is_elec = 1 if ("electronics" in sess.cart_categories or "electronics" in sess.categories) else 0

                abandon_bucket = int(abandon_ts.timestamp() // 3600)
                if abandon_bucket not in intent_cat_refs_cache:
                    intent_cat_refs_cache[abandon_bucket] = _compute_category_ref_prices(
                        hourly_cat_log_prices, abandon_ts
                    )
                c_refs, g_ref = intent_cat_refs_cache[abandon_bucket]
                cat_med_ref = c_refs.get(prim_cart_cat, g_ref)
                cart_price_rel = round(cart_avg / max(cat_med_ref, 1.0), 4)

                intent_rows.append(
                    {
                        "user_id": uid,
                        "user_session": sess.user_session,
                        "cart_abandon_time": abandon_ts.isoformat(),
                        "session_duration_sec": float(duration_sec),
                        "session_views_count": int(sess.views_count),
                        "session_categories_count": int(len(sess.categories)),
                        "session_brands_count": int(len(sess.brands)),
                        "session_unique_products": int(unique_prods),
                        "views_per_unique_product": float(views_per_prod),
                        "cart_items_count": int(sess.carts_count),
                        "cart_total_value": float(cart_total),
                        "cart_avg_price": float(cart_avg),
                        "cart_max_price": float(cart_max),
                        "is_electronics": int(is_elec),
                        "cart_price_vs_cat_median": float(cart_price_rel),
                        "prior_sessions_count": int(prior_sessions),
                        "prior_views_count": int(prior_views),
                        "prior_purchases_count": int(prior_purchases),
                        "prior_total_spend": float(round(prior_spend, 2)),
                        "prior_conversion_rate": float(prior_conv),
                        "days_since_first_seen": float(days_since_first),
                        "event_hour": int(abandon_ts.hour),
                        "day_of_week": int(dow),
                        "is_weekend": int(is_wknd),
                        "purchased_within_7d": int(1 if bought_in_7d else 0),
                    }
                )

                next_sess = sess_list[idx + 1] if (idx + 1) < len(sess_list) else None
                if next_sess is not None:
                    delta_hours = max(
                        0.1, (next_sess.start_time - abandon_ts).total_seconds() / 3600.0
                    )
                    if delta_hours <= 168.0:
                        hours_until_return = round(delta_hours, 2)
                        event_returned = 1
                    else:
                        hours_until_return = 168.0
                        event_returned = 0
                else:
                    remaining_h = max(0.5, (max_ts - abandon_ts).total_seconds() / 3600.0)
                    hours_until_return = round(min(168.0, remaining_h), 2)
                    event_returned = 0

                pref_hour = (
                    prior_hour_counter.most_common(1)[0][0]
                    if prior_hour_counter
                    else abandon_ts.hour
                )

                timing_rows.append(
                    {
                        "user_id": uid,
                        "user_session": sess.user_session,
                        "cart_abandon_time": abandon_ts.isoformat(),
                        "hours_until_return": float(hours_until_return),
                        "abandon_hour": int(abandon_ts.hour),
                        "abandon_day_of_week": int(dow),
                        "is_weekend": int(is_wknd),
                        "cart_total_value": float(cart_total),
                        "prior_sessions_count": int(prior_sessions),
                        "preferred_active_hour": int(pref_hour),
                        "event_returned": int(event_returned),
                    }
                )

            # Advance historical accumulators AFTER extracting features (zero leakage)
            prior_sessions += 1
            prior_views += sess.views_count
            prior_purchases += 1 if sess.purchases_count > 0 else 0
            prior_spend += sess.purchase_spend
            prior_hour_counter[sess.start_time.hour] += 1

    # Churn dataset using adaptive end-anchored cutoff
    churn_rows: list[dict[str, Any]] = []
    for uid in sorted(user_sessions):
        sess_list = user_sessions[uid]
        hist_sessions = [s for s in sess_list if s.end_time <= cutoff_ts]
        if not hist_sessions:
            continue

        future_sessions = [s for s in sess_list if cutoff_ts < s.start_time <= churn_horizon_ts]
        churned_30d = 1 if len(future_sessions) == 0 else 0

        first_visit = min(s.start_time for s in hist_sessions)
        last_visit = max(s.end_time for s in hist_sessions)
        recency_days = round(max(0.0, (cutoff_ts - last_visit).total_seconds() / 86400.0), 3)
        tenure_days = max(0.0, (cutoff_ts - first_visit).total_seconds() / 86400.0)
        active_span_days = round(max(0.0, (last_visit - first_visit).total_seconds() / 86400.0), 3)

        sessions_count = len(hist_sessions)
        events_count = sum(s.total_events for s in hist_sessions)
        views_count = sum(s.views_count for s in hist_sessions)
        total_spend = round(sum(s.purchase_spend for s in hist_sessions), 2)
        order_sessions = sum(1 for s in hist_sessions if s.purchases_count > 0)
        avg_order_val = round(total_spend / order_sessions, 2) if order_sessions > 0 else 0.0
        pages_per_sess = round(events_count / max(sessions_count, 1), 2)

        cart_sess_n = sum(1 for s in hist_sessions if s.carts_count > 0)
        abandoned_sess_n = sum(
            1 for s in hist_sessions if s.carts_count > 0 and s.purchases_count == 0
        )
        abandon_rate = (
            round(abandoned_sess_n / cart_sess_n, 4) if cart_sess_n > 0 else 0.0
        )

        early_events = sum(s.total_events for s in hist_sessions if s.end_time <= midpoint_prior_ts)
        recent_events = sum(s.total_events for s in hist_sessions if s.end_time > midpoint_prior_ts)
        trend_ratio = round((recent_events + 1.0) / (early_events + 1.0), 4)

        events_last_3d = sum(s.total_events for s in hist_sessions if s.end_time > recent_3d_ts)
        momentum_3d = round(min(1.0, max(0.0, events_last_3d / max(events_count, 1))), 4)
        rec_to_ten = round(min(1.0, max(0.0, recency_days / (tenure_days + 1.0))), 4)

        hist_products: set[int] = set()
        hist_brands: set[str] = set()
        hist_dates: set[str] = set()
        hist_cat_counts: Counter[str] = Counter()
        hist_prices: list[float] = []
        total_dur_sec = 0.0

        for s in hist_sessions:
            hist_products.update(s.products)
            hist_brands.update(s.brands)
            hist_dates.update(s.active_dates)
            hist_cat_counts.update(s.category_counts)
            hist_prices.extend(s.event_prices)
            total_dur_sec += max(0.0, (s.end_time - s.start_time).total_seconds())

        unique_prods = max(1, len(hist_products))
        unique_cats = max(1, len(hist_cat_counts))
        unique_brs = len(hist_brands)
        act_days = max(1, len(hist_dates))
        avg_sess_dur = round(total_dur_sec / max(sessions_count, 1), 2)
        views_per_prod = round(views_count / unique_prods, 4)

        if hist_prices:
            mean_p = sum(hist_prices) / len(hist_prices)
            if len(hist_prices) >= 2:
                var_p = sum((p - mean_p) ** 2 for p in hist_prices) / (len(hist_prices) - 1)
                std_p = round(math.sqrt(max(0.0, var_p)), 4)
            else:
                std_p = 0.0
            prim_cat = hist_cat_counts.most_common(1)[0][0] if hist_cat_counts else "unknown"
            cat_ref = churn_cat_refs.get(prim_cat, churn_global_ref)
            price_rel = round(mean_p / max(cat_ref, 1.0), 4)
        else:
            std_p = 0.0
            price_rel = 1.0

        churn_rows.append(
            {
                "user_id": uid,
                "cutoff_time": cutoff_ts.isoformat(),
                "recency_days": float(recency_days),
                "sessions_count_30d": int(sessions_count),
                "events_count_30d": int(events_count),
                "total_spend_30d": float(total_spend),
                "avg_order_value": float(avg_order_val),
                "pages_per_session": float(pages_per_sess),
                "cart_abandon_rate": float(abandon_rate),
                "activity_trend_ratio": float(trend_ratio),
                "active_span_days": float(active_span_days),
                "active_days": int(act_days),
                "unique_products": int(unique_prods),
                "unique_categories": int(unique_cats),
                "unique_brands": int(unique_brs),
                "std_price_viewed": float(std_p),
                "price_vs_cat_median": float(price_rel),
                "avg_session_dur_sec": float(avg_sess_dur),
                "views_per_unique_product": float(views_per_prod),
                "recency_to_tenure_ratio": float(rec_to_ten),
                "momentum_3d_ratio": float(momentum_3d),
                "churned_30d": int(churned_30d),
            }
        )

    return {
        "intent": intent_rows,
        "churn": churn_rows,
        "timing": timing_rows,
    }


def _churn_hash_key(row: dict[str, Any]) -> tuple[str, int]:
    uid = int(row["user_id"])
    digest = hashlib.md5(f"churn-{uid}".encode("utf-8")).hexdigest()
    return (digest, uid)


def _finalize_splits(unsplit: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Deterministically sort chronologically (intent/timing) and MD5-stratify (churn) 80/20."""
    intent_rows = sorted(
        unsplit["intent"],
        key=lambda r: (str(r["cart_abandon_time"]), int(r["user_id"]), str(r["user_session"])),
    )
    timing_rows = sorted(
        unsplit["timing"],
        key=lambda r: (str(r.get("cart_abandon_time", "")), int(r["user_id"]), str(r["user_session"])),
    )

    intent_train, intent_eval = _split_train_eval(intent_rows)
    timing_train, timing_eval = _split_train_eval(timing_rows)

    churn_all = unsplit["churn"]
    pos_churn = sorted((r for r in churn_all if r["churned_30d"] == 1), key=_churn_hash_key)
    neg_churn = sorted((r for r in churn_all if r["churned_30d"] == 0), key=_churn_hash_key)

    if pos_churn and neg_churn:
        p_tr, p_ev = _split_train_eval(pos_churn)
        n_tr, n_ev = _split_train_eval(neg_churn)
        churn_train = sorted(p_tr + n_tr, key=_churn_hash_key)
        churn_eval = sorted(p_ev + n_ev, key=_churn_hash_key)
    else:
        churn_sorted = sorted(churn_all, key=_churn_hash_key)
        churn_train, churn_eval = _split_train_eval(churn_sorted)

    return {
        "intent_train": intent_train,
        "intent_eval": intent_eval,
        "churn_train": churn_train,
        "churn_eval": churn_eval,
        "timing_train": timing_train,
        "timing_eval": timing_eval,
    }


def process_rees46_directory(
    rees46_dir: str | Path,
    max_rows_per_file: int | None = None,
    right_censor_days: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Stream REES46 CSV files and build Intent, Churn, and Timing feature tables."""
    folder = Path(rees46_dir)
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No REES46 CSV files found in {folder}")

    sessions_by_key: dict[tuple[int, str], SessionSummary] = {}
    user_purchases: dict[int, list[datetime]] = defaultdict(list)
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] = {}
    min_ts: datetime | None = None
    max_ts: datetime | None = None

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, row in enumerate(reader, start=1):
                if max_rows_per_file is not None and row_idx > max_rows_per_file:
                    break
                ts = _ingest_event_row(
                    row,
                    sessions_by_key,
                    user_purchases,
                    hourly_cat_log_prices=hourly_cat_log_prices,
                )
                if ts is not None:
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts

    if min_ts is None or max_ts is None:
        raise ValueError("REES46 CSV files contained zero valid event rows")

    unsplit = _build_unsplit_feature_rows(
        sessions_by_key,
        user_purchases,
        min_ts,
        max_ts,
        hourly_cat_log_prices=hourly_cat_log_prices,
        right_censor_days=right_censor_days,
    )
    return _finalize_splits(unsplit)


def _compute_run_fingerprint(
    csv_files: list[Path],
    n_partitions: int,
    max_rows_per_file: int | None,
    right_censor_days: int | None = None,
) -> dict[str, Any]:
    return {
        "n_partitions": n_partitions,
        "max_rows_per_file": max_rows_per_file,
        "right_censor_days": right_censor_days,
        "files": [
            {
                "name": p.name,
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in csv_files
        ],
    }


def _spool_raw_events_single_pass(
    csv_files: list[Path],
    spool_dir: Path,
    n_partitions: int,
    pending_indices: set[int],
    chunk_size: int,
    max_rows_per_file: int | None = None,
) -> tuple[datetime, datetime, dict[int, int], dict[tuple[int, str], list[float]]]:
    """Stream raw CSVs ONCE, routing rows for pending partitions to per-partition spool CSVs."""
    from src.data_prep.chunked_io import ChunkedCSVReader

    spool_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[int, Any] = {}
    writers: dict[int, csv.DictWriter[str]] = {}
    counts: dict[int, int] = {idx: 0 for idx in pending_indices}
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] = {}
    min_ts: datetime | None = None
    max_ts: datetime | None = None

    try:
        for idx in sorted(pending_indices):
            spool_path = spool_dir / f"spool_partition_{idx}.csv"
            fh = spool_path.open("w", encoding="utf-8", newline="")
            handles[idx] = fh
            writer = csv.DictWriter(fh, fieldnames=REES46_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writers[idx] = writer

        for csv_path in csv_files:
            reader = ChunkedCSVReader(
                csv_path=csv_path,
                chunk_size=chunk_size,
                usecols=REES46_FIELDS,
                max_rows=max_rows_per_file,
            )
            for chunk in reader.iter_chunks():
                if isinstance(chunk, list):
                    for row in chunk:
                        uid = _parse_int(row.get("user_id"))
                        if uid is None:
                            continue
                        try:
                            ts = parse_rees46_timestamp(row.get("event_time"))
                        except ValueError:
                            continue
                        if min_ts is None or ts < min_ts:
                            min_ts = ts
                        if max_ts is None or ts > max_ts:
                            max_ts = ts

                        price = _parse_price(row.get("price"))
                        cat_code = _clean_text(row.get("category_code"))
                        cat_main = cat_code.split(".")[0] if cat_code else "unknown"
                        _record_hourly_cat_price(hourly_cat_log_prices, ts, cat_main, price)

                        part_idx = uid % n_partitions
                        if part_idx in writers:
                            writers[part_idx].writerow(
                                {
                                    "event_time": _clean_text(row.get("event_time")),
                                    "event_type": _clean_text(row.get("event_type")),
                                    "product_id": _clean_text(row.get("product_id")),
                                    "category_code": cat_code,
                                    "brand": _clean_text(row.get("brand")),
                                    "price": _clean_text(row.get("price")),
                                    "user_id": str(uid),
                                    "user_session": _clean_text(row.get("user_session")),
                                }
                            )
                            counts[part_idx] += 1
                else:
                    # Vectorized pandas fast path (zero Python per-row dict conversion)
                    import numpy as np  # type: ignore[import-untyped]
                    import pandas as pd  # type: ignore[import-untyped]

                    sub = chunk.dropna(subset=["user_id", "event_time"]).copy()
                    if sub.empty:
                        continue
                    sub["user_id"] = pd.to_numeric(sub["user_id"], errors="coerce")
                    sub = sub.dropna(subset=["user_id"])
                    if sub.empty:
                        continue
                    sub["user_id"] = sub["user_id"].astype("int64")

                    ts_parsed = pd.to_datetime(
                        sub["event_time"].astype(str).str.removesuffix(" UTC"),
                        format="%Y-%m-%d %H:%M:%S",
                        utc=True,
                        errors="coerce",
                    )
                    valid_ts = ts_parsed.notna()
                    if not valid_ts.any():
                        continue
                    sub = sub.loc[valid_ts].copy()
                    ts_parsed = ts_parsed.loc[valid_ts]

                    c_min = ts_parsed.min().to_pydatetime()
                    c_max = ts_parsed.max().to_pydatetime()
                    if min_ts is None or c_min < min_ts:
                        min_ts = c_min
                    if max_ts is None or c_max > max_ts:
                        max_ts = c_max

                    prices = pd.to_numeric(sub["price"], errors="coerce").fillna(0.0).clip(lower=0.0)
                    pos_mask = prices > 0.0
                    if pos_mask.any():
                        cat_col = sub.loc[pos_mask, "category_code"].fillna("").astype(str).str.strip()
                        cat_col = cat_col.where(cat_col.str.lower() != "nan", "")
                        cat_main_s = cat_col.str.split(".", n=1).str[0].where(cat_col != "", "unknown")
                        hb_s = (ts_parsed.loc[pos_mask].astype("int64") // 3_600_000_000_000).astype("int64")
                        log_p = np.log(prices.loc[pos_mask].to_numpy(dtype=np.float64))
                        agg_p = (
                            pd.DataFrame({"hb": hb_s.to_numpy(), "cat": cat_main_s.to_numpy(), "lp": log_p})
                            .groupby(["hb", "cat"], sort=False)["lp"]
                            .agg(["sum", "count"])
                        )
                        for (hb_val, cat_val), r_agg in agg_p.iterrows():
                            k = (int(hb_val), str(cat_val))
                            acc = hourly_cat_log_prices.get(k)
                            if acc is None:
                                hourly_cat_log_prices[k] = [float(r_agg["sum"]), float(r_agg["count"])]
                            else:
                                acc[0] += float(r_agg["sum"])
                                acc[1] += float(r_agg["count"])

                    sub["_part"] = sub["user_id"] % n_partitions
                    sub = sub.loc[sub["_part"].isin(pending_indices)]
                    if sub.empty:
                        continue
                    for part_idx, grp in sub.groupby("_part", sort=False):
                        p_int = int(part_idx)
                        out_grp = grp[REES46_FIELDS]
                        out_grp.to_csv(handles[p_int], header=False, index=False)
                        counts[p_int] += len(out_grp)
    finally:
        for fh in handles.values():
            fh.close()

    if min_ts is None or max_ts is None:
        raise ValueError("REES46 CSV files contained zero valid event rows")

    return min_ts, max_ts, counts, hourly_cat_log_prices


def _process_spooled_partition(
    spool_path: Path,
    min_ts: datetime,
    max_ts: datetime,
    hourly_cat_log_prices: dict[tuple[int, str], list[float]] | None = None,
    right_censor_days: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build feature rows for a single spooled user partition."""
    sessions_by_key: dict[tuple[int, str], SessionSummary] = {}
    user_purchases: dict[int, list[datetime]] = defaultdict(list)

    with spool_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            _ingest_event_row(row, sessions_by_key, user_purchases)

    if not sessions_by_key:
        return {"intent": [], "churn": [], "timing": []}

    return _build_unsplit_feature_rows(
        sessions_by_key,
        user_purchases,
        min_ts,
        max_ts,
        hourly_cat_log_prices=hourly_cat_log_prices,
        right_censor_days=right_censor_days,
    )


def process_rees46_chunked(
    rees46_dir: str | Path,
    output_dir: str | Path,
    chunk_size: int = 2_000_000,
    n_partitions: int = 4,
    n_workers: int = 1,
    checkpoint_dir: str | Path | None = None,
    max_rows_per_file: int | None = None,
    schema_path: str | Path | None = None,
    right_censor_days: int | None = None,
) -> dict[str, str]:
    """Single-pass spooled, partition-aware REES46 processor with checkpoint/resume support."""
    from src.data_prep.chunked_io import CheckpointManager, PartitionWriter
    from src.utils.storage import write_tabular_records

    if n_partitions <= 0:
        raise ValueError(f"n_partitions must be positive, got {n_partitions}")

    folder = Path(rees46_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No REES46 CSV files found in {folder}")

    cp = CheckpointManager(checkpoint_dir) if checkpoint_dir else None
    part_dir = (
        Path(checkpoint_dir) / "partitions"
        if checkpoint_dir is not None
        else out_dir / "_tmp_partitions"
    )
    part_writer = PartitionWriter(part_dir)

    fingerprint = _compute_run_fingerprint(
        csv_files, n_partitions, max_rows_per_file, right_censor_days=right_censor_days
    )
    if cp is not None:
        existing_fp = cp.get_run_meta("fingerprint")
        if existing_fp is not None and cp.completed_count > 0 and existing_fp != fingerprint:
            raise ValueError(
                "Checkpoint fingerprint mismatch (n_partitions, max_rows_per_file, or input "
                "CSVs changed). Call CheckpointManager.reset() or use a new checkpoint_dir."
            )
        if existing_fp is None:
            cp.set_run_meta("fingerprint", fingerprint)

    # Determine which partitions are already cached vs pending
    merged_unsplit: dict[str, list[dict[str, Any]]] = {
        "intent": [],
        "churn": [],
        "timing": [],
    }
    pending_indices: set[int] = set()
    for part_idx in range(n_partitions):
        part_id = f"partition_{part_idx}"
        if cp and cp.is_completed(part_id) and part_writer.has_partition(part_id):
            print(f"[REES46 Chunked] Skipping {part_id} — already checkpointed")
            cached = part_writer.read_partition(part_id)
            for key in merged_unsplit:
                merged_unsplit[key].extend(cached.get(key, []))
        else:
            pending_indices.add(part_idx)

    # --- Pass 1 + Pass 2 only for pending partitions ---
    if pending_indices:
        spool_dir = out_dir / "_tmp_spool"
        print(
            f"[REES46 Chunked] Pass 1: Single-pass streaming spool for "
            f"{len(pending_indices)}/{n_partitions} pending partitions..."
        )
        try:
            min_ts, max_ts, part_row_counts, hourly_cat_log_prices = _spool_raw_events_single_pass(
                csv_files=csv_files,
                spool_dir=spool_dir,
                n_partitions=n_partitions,
                pending_indices=pending_indices,
                chunk_size=chunk_size,
                max_rows_per_file=max_rows_per_file,
            )
            if cp is not None:
                # Merge with any previously persisted hourly price stats on partial resume
                prev_hourly = _deserialize_hourly_prices(cp.get_run_meta("hourly_cat_log_prices"))
                if prev_hourly:
                    hourly_cat_log_prices = prev_hourly
                else:
                    cp.set_run_meta(
                        "hourly_cat_log_prices", _serialize_hourly_prices(hourly_cat_log_prices)
                    )
                cp.set_run_meta("min_ts", min_ts.isoformat())
                cp.set_run_meta("max_ts", max_ts.isoformat())

            def _run_one(part_idx: int) -> tuple[str, int, dict[str, list[dict[str, Any]]]]:
                part_id = f"partition_{part_idx}"
                spool_path = spool_dir / f"spool_partition_{part_idx}.csv"
                print(
                    f"[REES46 Chunked] Processing {part_id} "
                    f"({part_row_counts[part_idx]:,} events)..."
                )
                res = _process_spooled_partition(
                    spool_path,
                    min_ts=min_ts,
                    max_ts=max_ts,
                    hourly_cat_log_prices=hourly_cat_log_prices,
                    right_censor_days=right_censor_days,
                )
                part_writer.write_partition(part_id, res)
                return part_id, part_row_counts[part_idx], res

            sorted_pending = sorted(pending_indices)
            effective_workers = max(1, min(n_workers, len(sorted_pending)))
            if effective_workers > 1:
                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    futures = [pool.submit(_run_one, idx) for idx in sorted_pending]
                    for future in as_completed(futures):
                        part_id, n_events, part_res = future.result()
                        for key in merged_unsplit:
                            merged_unsplit[key].extend(part_res.get(key, []))
                        if cp:
                            cp.mark_completed(
                                part_id,
                                metadata={
                                    "events": n_events,
                                    "intent_rows": len(part_res.get("intent", [])),
                                },
                            )
            else:
                for idx in sorted_pending:
                    part_id, n_events, part_res = _run_one(idx)
                    for key in merged_unsplit:
                        merged_unsplit[key].extend(part_res.get(key, []))
                    if cp:
                        cp.mark_completed(
                            part_id,
                            metadata={
                                "events": n_events,
                                "intent_rows": len(part_res.get("intent", [])),
                            },
                        )
                    gc.collect()
        finally:
            if spool_dir.exists():
                for f in spool_dir.glob("*"):
                    f.unlink(missing_ok=True)
                try:
                    spool_dir.rmdir()
                except OSError:
                    pass

    # --- Pass 3: Merge, split, optionally validate schema, and write outputs ---
    final_splits = _finalize_splits(merged_unsplit)

    if schema_path is not None:
        from src.utils.feature_schema import FeatureSchemaRegistry

        registry = FeatureSchemaRegistry.from_yaml(schema_path)
        table_model_map = {
            "intent_train": "intent_classifier",
            "intent_eval": "intent_classifier",
            "churn_train": "churn_predictor",
            "churn_eval": "churn_predictor",
            "timing_train": "timing_optimizer",
            "timing_eval": "timing_optimizer",
        }
        for table_name, records in final_splits.items():
            if not records:
                continue
            spec = registry.get(table_model_map[table_name])
            errors = spec.validate_records(records, require_target=True)
            if errors:
                raise ValueError(
                    f"Schema validation failed for '{table_name}': {errors[:5]}"
                )

    output_paths: dict[str, str] = {}
    for table_name, records in final_splits.items():
        if records:
            out_file = out_dir / f"{table_name}.parquet"
            write_tabular_records(records, out_file)
            output_paths[table_name] = str(out_file)
            print(f"[REES46 Chunked] Wrote {table_name}: {len(records):,} rows -> {out_file}")

    if checkpoint_dir is None:
        part_writer.cleanup()
        try:
            part_dir.rmdir()
        except OSError:
            pass

    return output_paths
