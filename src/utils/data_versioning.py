"""Versioned dataset resolution, lineage manifest I/O, and Airflow UI adapters."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RAW_PREFIX = "Abadon_data_raw_v"
PREPROCESS_PREFIX = "Abadon_data_preprocess_v"
AUTO_TRIGGER_VAR_KEY = "AUTO_TRIGGER_TRAINING"
AVAILABLE_VERSIONS_VAR_KEY = "AVAILABLE_PREPROCESS_VERSIONS"
LINEAGE_MANIFEST_FILENAME = "lineage_manifest.json"

_RAW_VERSION_RE = re.compile(r"^Abadon_data_raw_v(?P<num>\d+)$")
_RAW_SHORTHAND_RE = re.compile(r"^v(?P<num>\d+)$")
_PREPROCESS_VERSION_RE = re.compile(
    r"^Abadon_data_preprocess_v(?P<num>\d+)(?:_(?P<suffix>[A-Za-z0-9_-]+))?$"
)
_PREPROCESS_SHORTHAND_RE = re.compile(
    r"^v(?P<num>\d+)(?:_(?P<suffix>[A-Za-z0-9_-]+))?$"
)
_SAFE_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _ensure_safe_segment(value: str, label: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return cleaned


def _normalize_raw_name(requested: str) -> str:
    cleaned = _ensure_safe_segment(requested, "raw_version")
    if _RAW_VERSION_RE.match(cleaned):
        return cleaned
    shorthand = _RAW_SHORTHAND_RE.match(cleaned)
    if shorthand:
        return f"{RAW_PREFIX}{int(shorthand.group('num'))}"
    raise ValueError(
        f"Invalid raw_version {requested!r}. Expected 'latest', 'v<N>', or '{RAW_PREFIX}<N>'."
    )


def _normalize_preprocess_name(requested: str) -> str:
    cleaned = _ensure_safe_segment(requested, "preprocess_version")
    if _PREPROCESS_VERSION_RE.match(cleaned):
        return cleaned
    shorthand = _PREPROCESS_SHORTHAND_RE.match(cleaned)
    if shorthand:
        num = int(shorthand.group("num"))
        suffix = shorthand.group("suffix")
        return f"{PREPROCESS_PREFIX}{num}_{suffix}" if suffix else f"{PREPROCESS_PREFIX}{num}"
    raise ValueError(
        f"Invalid preprocess_version {requested!r}. "
        f"Expected 'latest', 'v<N>', or '{PREPROCESS_PREFIX}<N>[_<suffix>]'."
    )


def _get_airflow_variable_cls(variable_cls: Any = None) -> Any | None:
    if variable_cls is not None:
        return variable_cls
    try:
        from airflow.models import Variable  # type: ignore[import-not-found]

        return Variable
    except Exception:
        return None


def list_raw_versions(data_root: str | Path) -> list[str]:
    """List raw snapshot directory names sorted numerically by version number."""
    raw_root = Path(data_root) / "raw"
    if not raw_root.exists():
        return []
    matched: list[tuple[int, str]] = []
    for entry in raw_root.iterdir():
        if not entry.is_dir():
            continue
        m = _RAW_VERSION_RE.match(entry.name)
        if m:
            matched.append((int(m.group("num")), entry.name))
    matched.sort(key=lambda item: (item[0], item[1]))
    return [name for _, name in matched]


def _parse_manifest_timestamp(raw_ts: Any, fallback_mtime: float) -> float:
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return fallback_mtime


def list_preprocess_versions(data_root: str | Path) -> list[str]:
    """List valid preprocessed snapshot directories sorted by version, created_at, and mtime."""
    processed_root = Path(data_root) / "processed"
    if not processed_root.exists():
        return []
    matched: list[tuple[int, float, float, str]] = []
    for entry in processed_root.iterdir():
        if not entry.is_dir():
            continue
        m = _PREPROCESS_VERSION_RE.match(entry.name)
        if not m:
            continue
        has_content = (entry / "ml").is_dir() or (entry / LINEAGE_MANIFEST_FILENAME).is_file()
        if not has_content:
            continue
        manifest = read_lineage_manifest(entry)
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        sort_ts = _parse_manifest_timestamp(manifest.get("created_at"), mtime)
        matched.append((int(m.group("num")), sort_ts, mtime, entry.name))
    matched.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [item[3] for item in matched]


def resolve_raw_version(
    data_root: str | Path, requested: str | None = "latest"
) -> tuple[str, Path]:
    """Resolve 'latest' or an explicit raw snapshot name into (version_name, raw_dir)."""
    root = Path(data_root)
    raw_root = root / "raw"
    available = list_raw_versions(root)
    req_str = (requested or "latest").strip() or "latest"

    if req_str.lower() == "latest":
        if not available:
            raise FileNotFoundError(
                f"No raw snapshot directories found under {raw_root}. "
                f"Create '{RAW_PREFIX}0/rees46/*.csv' or enable USE_SYNTHETIC_DEMO=true."
            )
        selected = available[-1]
        return selected, raw_root / selected

    normalized = _normalize_raw_name(req_str)
    target = raw_root / normalized
    if not target.is_dir():
        raise FileNotFoundError(
            f"Raw version '{normalized}' not found under {raw_root}. "
            f"Available versions: {available}"
        )
    return normalized, target


def derive_preprocess_version(raw_version: str, suffix: str | None = None) -> str:
    """Derive the deterministic preprocess folder name from raw_version and optional suffix."""
    normalized_raw = _normalize_raw_name(raw_version)
    m = _RAW_VERSION_RE.match(normalized_raw)
    assert m is not None
    base = f"{PREPROCESS_PREFIX}{int(m.group('num'))}"
    if suffix is None:
        return base
    cleaned_suffix = suffix.strip()
    if not cleaned_suffix:
        return base
    _ensure_safe_segment(cleaned_suffix, "preprocess_suffix")
    if not _SAFE_SUFFIX_RE.match(cleaned_suffix):
        raise ValueError(
            f"Invalid preprocess_suffix {suffix!r}. Allowed characters: [A-Za-z0-9_-]."
        )
    return f"{base}_{cleaned_suffix}"


def resolve_preprocess_version(
    data_root: str | Path, requested: str | None = "latest"
) -> tuple[str, Path]:
    """Resolve 'latest' or an explicit preprocess snapshot name into (version_name, dir)."""
    root = Path(data_root)
    processed_root = root / "processed"
    available = list_preprocess_versions(root)
    req_str = (requested or "latest").strip() or "latest"

    if req_str.lower() == "latest":
        if not available:
            raise FileNotFoundError(
                f"No preprocessed versions found under {processed_root}. "
                "Run 'cart_abandon_data_pipeline' first."
            )
        selected = available[-1]
        return selected, processed_root / selected

    normalized = _normalize_preprocess_name(req_str)
    target = processed_root / normalized
    if not target.is_dir() or normalized not in available:
        raise FileNotFoundError(
            f"Preprocess version '{normalized}' not found under {processed_root}. "
            f"Available versions: {available}"
        )
    return normalized, target


def write_lineage_manifest(preprocess_dir: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write or update lineage_manifest.json inside preprocess_dir."""
    target = Path(preprocess_dir) / LINEAGE_MANIFEST_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(target)
    return target


def read_lineage_manifest(preprocess_dir: str | Path) -> dict[str, Any]:
    """Read lineage_manifest.json from preprocess_dir, returning {} if missing or invalid."""
    target = Path(preprocess_dir) / LINEAGE_MANIFEST_FILENAME
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def coerce_bool(value: Any, default: bool = False) -> bool:
    """Coerce Airflow Param/conf/env string or boolean values safely."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def extract_airflow_param(
    context: dict[str, Any],
    key: str,
    env_key: str | None = None,
    default: Any = None,
) -> Any:
    """Extract parameter with precedence: dag_run.conf -> params -> env var -> default."""
    dag_run = context.get("dag_run")
    conf = getattr(dag_run, "conf", None)
    if conf is None and isinstance(dag_run, dict):
        conf = dag_run.get("conf")
    if isinstance(conf, dict) and key in conf:
        val = conf[key]
        if val is not None and not (isinstance(val, str) and val.strip() == ""):
            return val

    params = context.get("params")
    if isinstance(params, dict) and key in params:
        val = params[key]
        if val is not None and not (isinstance(val, str) and val.strip() == ""):
            return val

    if env_key:
        env_val = os.getenv(env_key, "").strip()
        if env_val != "":
            return env_val

    return default


def pull_task_xcom(context: dict[str, Any], task_id: str) -> dict[str, Any] | None:
    """Safely pull a dict payload from an upstream Airflow TaskInstance XCom."""
    ti = context.get("ti")
    if ti is None:
        return None
    pull_fn = getattr(ti, "xcom_pull", None)
    if not callable(pull_fn):
        return None
    try:
        data = pull_fn(task_ids=task_id)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def sync_airflow_variables(
    data_root: str | Path,
    init_auto_trigger_default: str | None = "true",
    variable_cls: Any = None,
) -> list[str]:
    """Sync AVAILABLE_PREPROCESS_VERSIONS and initialize AUTO_TRIGGER_TRAINING if unset."""
    versions = list_preprocess_versions(data_root)
    var_cls = _get_airflow_variable_cls(variable_cls)
    if var_cls is None:
        return versions

    try:
        var_cls.set(
            AVAILABLE_VERSIONS_VAR_KEY,
            json.dumps(versions),
            description="Preprocessed dataset versions currently available on local storage.",
        )
        if init_auto_trigger_default is not None:
            existing = var_cls.get(AUTO_TRIGGER_VAR_KEY, default_var=None)
            if existing is None or (isinstance(existing, str) and existing.strip() == ""):
                var_cls.set(
                    AUTO_TRIGGER_VAR_KEY,
                    str(init_auto_trigger_default),
                    description="Toggle ('true'/'false') auto-triggering cart_abandon_ml_training after data prep.",
                )
    except Exception:
        # Gracefully ignore when Airflow metadata DB is uninitialized (e.g. unit tests)
        pass
    return versions


def should_auto_trigger_training(
    override_value: Any = "use_airflow_variable",
    env_default: str = "true",
    variable_cls: Any = None,
) -> bool:
    """Decide whether data_dag should trigger training_dag based on run override or Airflow Variable."""
    override_str = "" if override_value is None else str(override_value).strip().lower()
    if override_str not in {"", "use_airflow_variable"}:
        return coerce_bool(override_value, default=True)

    raw_setting: Any = None
    var_cls = _get_airflow_variable_cls(variable_cls)
    if var_cls is not None:
        try:
            raw_setting = var_cls.get(AUTO_TRIGGER_VAR_KEY, default_var=None)
        except Exception:
            raw_setting = None

    if raw_setting is None or (isinstance(raw_setting, str) and raw_setting.strip() == ""):
        raw_setting = os.getenv(AUTO_TRIGGER_VAR_KEY, env_default)

    return coerce_bool(raw_setting, default=coerce_bool(env_default, True))
