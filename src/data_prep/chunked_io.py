"""Chunked I/O utilities for processing large CSV datasets with checkpoint/resume support."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _validate_safe_id(identifier: str, label: str) -> str:
    if (
        not identifier
        or "/" in identifier
        or "\\" in identifier
        or ".." in identifier
        or Path(identifier).name != identifier
    ):
        raise ValueError(f"Invalid {label}: {identifier!r}")
    return identifier


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and (not val.strip() or val.strip().lower() == "nan"):
        return True
    return False


@dataclass
class ChunkedCSVReader:
    """Memory-bounded CSV reader supporting pandas DataFrame chunks or stdlib dict chunks."""

    csv_path: str | Path
    chunk_size: int = 500_000
    usecols: list[str] | None = None
    dtype: dict[str, str] | None = None
    parse_dates: list[str] | None = None
    max_rows: int | None = None

    def __post_init__(self) -> None:
        self.csv_path = Path(self.csv_path)
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")

    def iter_dict_chunks(self) -> Iterator[list[dict[str, str]]]:
        """Yield lists of row dicts of up to ``chunk_size`` rows using stdlib csv."""
        batch: list[dict[str, str]] = []
        rows_seen = 0
        wanted = set(self.usecols) if self.usecols else None

        with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if self.max_rows is not None and rows_seen >= self.max_rows:
                    break
                rows_seen += 1
                if wanted is not None:
                    row = {k: row[k] for k in wanted if k in row}
                batch.append(row)
                if len(batch) >= self.chunk_size:
                    yield batch
                    batch = []

        if batch:
            yield batch

    def iter_chunks(self) -> Iterator[Any]:
        """Yield pandas DataFrame chunks when pandas is available, else dict-list chunks."""
        try:
            import pandas as pd  # type: ignore[import-untyped]

            kwargs: dict[str, Any] = {
                "chunksize": self.chunk_size,
            }
            if self.usecols is not None:
                kwargs["usecols"] = self.usecols
            if self.dtype is not None:
                kwargs["dtype"] = self.dtype
            if self.parse_dates is not None:
                kwargs["parse_dates"] = self.parse_dates
            if self.max_rows is not None:
                kwargs["nrows"] = self.max_rows

            yield from pd.read_csv(self.csv_path, **kwargs)
        except ImportError:
            yield from self.iter_dict_chunks()


@dataclass
class PartitionWriter:
    """Persist and reload intermediate per-partition table results for crash recovery."""

    partition_dir: str | Path

    def __post_init__(self) -> None:
        self.partition_dir = Path(self.partition_dir)
        self.partition_dir.mkdir(parents=True, exist_ok=True)

    def _partition_path(self, partition_id: str) -> Path:
        safe_id = _validate_safe_id(partition_id, "partition_id")
        return self.partition_dir / f"{safe_id}.json"

    def has_partition(self, partition_id: str) -> bool:
        return self._partition_path(partition_id).exists()

    def write_partition(
        self, partition_id: str, tables: dict[str, list[dict[str, Any]]]
    ) -> Path:
        target = self._partition_path(partition_id)
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(tables, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(target)
        return target

    def read_partition(self, partition_id: str) -> dict[str, list[dict[str, Any]]]:
        target = self._partition_path(partition_id)
        if not target.exists():
            raise FileNotFoundError(f"Partition cache not found: {target}")
        return json.loads(target.read_text(encoding="utf-8"))

    def cleanup(self) -> None:
        """Remove all stored partition cache and temporary files."""
        for pattern in ("*.json", "*.tmp"):
            for cache_file in self.partition_dir.glob(pattern):
                cache_file.unlink(missing_ok=True)


@dataclass
class CheckpointManager:
    """Save/load processing state for crash-resilient pipelines."""

    checkpoint_dir: str | Path
    checkpoint_file: str = "pipeline_checkpoint.json"
    _state: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    @property
    def _path(self) -> Path:
        return self.checkpoint_dir / self.checkpoint_file

    def _default_state(self) -> dict[str, Any]:
        return {
            "completed_partitions": [],
            "metadata": {},
            "run_meta": {},
            "last_updated": None,
        }

    def _load(self) -> None:
        if self._path.exists():
            raw = self._path.read_text(encoding="utf-8").strip()
            if not raw:
                self._state = self._default_state()
                return
            try:
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    raise ValueError("Checkpoint root must be a JSON object")
                self._state = {**self._default_state(), **loaded}
            except (json.JSONDecodeError, ValueError):
                backup = self._path.with_suffix(".json.corrupt")
                try:
                    self._path.replace(backup)
                except OSError:
                    pass
                self._state = self._default_state()
        else:
            self._state = self._default_state()

    def _save(self) -> None:
        self._state["last_updated"] = datetime.now(timezone.utc).isoformat()
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self._state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self._path)

    def is_completed(self, partition_id: str) -> bool:
        return partition_id in self._state.get("completed_partitions", [])

    def mark_completed(self, partition_id: str, metadata: dict[str, Any] | None = None) -> None:
        completed = self._state.setdefault("completed_partitions", [])
        if partition_id not in completed:
            completed.append(partition_id)
        if metadata:
            self._state.setdefault("metadata", {})[partition_id] = metadata
        self._save()

    def get_metadata(self, partition_id: str) -> dict[str, Any]:
        return self._state.get("metadata", {}).get(partition_id, {})

    def get_run_meta(self, key: str, default: Any = None) -> Any:
        return self._state.get("run_meta", {}).get(key, default)

    def set_run_meta(self, key: str, value: Any) -> None:
        self._state.setdefault("run_meta", {})[key] = value
        self._save()

    def reset(self) -> None:
        self._state = self._default_state()
        self._save()

    @property
    def completed_count(self) -> int:
        return len(self._state.get("completed_partitions", []))


def scan_user_ids_chunked(
    csv_path: str | Path,
    chunk_size: int = 500_000,
    user_id_col: str = "user_id",
    max_rows: int | None = None,
) -> set[int]:
    """Scan a CSV file in chunks to collect unique user_ids without loading full data."""
    reader = ChunkedCSVReader(
        csv_path=csv_path,
        chunk_size=chunk_size,
        usecols=[user_id_col],
        max_rows=max_rows,
    )
    user_ids: set[int] = set()
    for chunk in reader.iter_chunks():
        if isinstance(chunk, list):
            for row in chunk:
                raw_uid = row.get(user_id_col)
                if not _is_missing_scalar(raw_uid):
                    try:
                        user_ids.add(int(float(raw_uid)))
                    except (TypeError, ValueError):
                        continue
        else:
            valid = chunk[user_id_col].dropna()
            for u in valid.unique():
                try:
                    user_ids.add(int(u))
                except (TypeError, ValueError):
                    continue
    return user_ids


def partition_user_ids(user_ids: set[int], n_partitions: int) -> list[set[int]]:
    """Partition user_ids by modulo so all sessions of a user land in the same partition."""
    if n_partitions <= 0:
        raise ValueError(f"n_partitions must be positive, got {n_partitions}")
    partitions: list[set[int]] = [set() for _ in range(n_partitions)]
    for uid in user_ids:
        partitions[uid % n_partitions].add(uid)
    return partitions


def iter_chunks_for_users(
    csv_path: str | Path,
    target_users: set[int],
    chunk_size: int = 2_000_000,
    user_id_col: str = "user_id",
    dtype: dict[str, str] | None = None,
    parse_dates: list[str] | None = None,
    max_rows: int | None = None,
) -> Iterator[Any]:
    """Yield chunks filtered to only rows belonging to target_users."""
    reader = ChunkedCSVReader(
        csv_path=csv_path,
        chunk_size=chunk_size,
        dtype=dtype,
        parse_dates=parse_dates,
        max_rows=max_rows,
    )
    for chunk in reader.iter_chunks():
        if isinstance(chunk, list):
            filtered = []
            for row in chunk:
                raw_uid = row.get(user_id_col)
                if _is_missing_scalar(raw_uid):
                    continue
                try:
                    if int(float(raw_uid)) in target_users:
                        filtered.append(row)
                except (TypeError, ValueError):
                    continue
            if filtered:
                yield filtered
        else:
            valid = chunk.dropna(subset=[user_id_col])
            filtered = valid[valid[user_id_col].astype("int64").isin(target_users)]
            if len(filtered) > 0:
                yield filtered


@dataclass
class PipelineStatus:
    """Track overall pipeline progress across multiple stages."""

    status_path: Path
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status_path = Path(self.status_path)
        if self.status_path.exists():
            raw = self.status_path.read_text(encoding="utf-8").strip()
            if not raw:
                self.stages = {}
                return
            try:
                data = json.loads(raw)
                self.stages = data.get("stages", {}) if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                backup = self.status_path.with_suffix(".json.corrupt")
                try:
                    self.status_path.replace(backup)
                except OSError:
                    pass
                self.stages = {}

    def update_stage(self, stage_name: str, status: str, **kwargs: Any) -> None:
        clean_kwargs = {k: v for k, v in kwargs.items() if k != "status"}
        self.stages[stage_name] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **clean_kwargs,
        }
        self._save()

    def get_stage(self, stage_name: str) -> dict[str, Any]:
        return self.stages.get(stage_name, {"status": "not_started"})

    def is_stage_done(self, stage_name: str) -> bool:
        return self.stages.get(stage_name, {}).get("status") == "completed"

    def reset_stages(self, stage_names: list[str]) -> None:
        """Remove specified stage records and persist status for clean retraining."""
        removed = False
        for name in stage_names:
            if name in self.stages:
                del self.stages[name]
                removed = True
        if removed:
            self._save()

    def _save(self) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.status_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"stages": self.stages}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self.status_path)
