"""Chunked I/O utilities for processing large CSV datasets with checkpoint/resume support."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass
class CheckpointManager:
    """Save/load processing state for crash-resilient pipelines.
    
    Stores checkpoint as JSON with:
    - completed_partitions: list of partition IDs already processed
    - metadata: arbitrary dict for pipeline-specific state
    - last_updated: ISO timestamp
    
    Usage on Colab with 3 Gmail accounts:
        cp = CheckpointManager('/content/drive/MyDrive/cart-abandonment/checkpoints')
        if cp.is_completed('partition_0'):
            print('Skipping partition 0 — already done')
        else:
            process_partition(0)
            cp.mark_completed('partition_0', metadata={'rows': 50000})
    """
    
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
    
    def _load(self) -> None:
        if self._path.exists():
            self._state = json.loads(self._path.read_text(encoding="utf-8"))
        else:
            self._state = {
                "completed_partitions": [],
                "metadata": {},
                "last_updated": None,
            }
    
    def _save(self) -> None:
        self._state["last_updated"] = datetime.now(timezone.utc).isoformat()
        self._path.write_text(
            json.dumps(self._state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    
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
    
    def reset(self) -> None:
        self._state = {"completed_partitions": [], "metadata": {}, "last_updated": None}
        self._save()
    
    @property
    def completed_count(self) -> int:
        return len(self._state.get("completed_partitions", []))


def scan_user_ids_chunked(
    csv_path: str | Path,
    chunk_size: int = 500_000,
    user_id_col: str = "user_id",
) -> set[int]:
    """Scan a CSV file in chunks to collect unique user_ids without loading full data."""
    import pandas as pd
    
    user_ids: set[int] = set()
    for chunk in pd.read_csv(
        csv_path,
        usecols=[user_id_col],
        dtype={user_id_col: "int64"},
        chunksize=chunk_size,
    ):
        user_ids.update(chunk[user_id_col].unique())
    return user_ids


def partition_user_ids(user_ids: set[int], n_partitions: int) -> list[set[int]]:
    """Partition user_ids by modulo for embarrassingly parallel processing.
    
    Uses user_id % n_partitions to ensure all sessions of a user 
    land in the same partition (required for temporal feature engineering).
    """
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
) -> Iterator[Any]:
    """Yield DataFrame chunks filtered to only rows belonging to target_users.
    
    Memory-efficient: reads chunk_size rows at a time, filters immediately.
    """
    import pandas as pd
    
    for chunk in pd.read_csv(
        csv_path,
        dtype=dtype,
        parse_dates=parse_dates,
        chunksize=chunk_size,
    ):
        filtered = chunk[chunk[user_id_col].isin(target_users)]
        if len(filtered) > 0:
            yield filtered


@dataclass
class PipelineStatus:
    """Track overall pipeline progress across multiple stages.
    
    Designed for the 3-Gmail Colab rotation workflow:
    - Gmail 1 starts training, saves status to Drive
    - Gmail 1 crashes/runs out of compute
    - Gmail 2 mounts same Drive, reads status, resumes from last checkpoint
    """
    
    status_path: Path
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        self.status_path = Path(self.status_path)
        if self.status_path.exists():
            data = json.loads(self.status_path.read_text(encoding="utf-8"))
            self.stages = data.get("stages", {})
    
    def update_stage(self, stage_name: str, status: str, **kwargs: Any) -> None:
        self.stages[stage_name] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **kwargs,
        }
        self._save()
    
    def get_stage(self, stage_name: str) -> dict[str, Any]:
        return self.stages.get(stage_name, {"status": "not_started"})
    
    def is_stage_done(self, stage_name: str) -> bool:
        return self.stages.get(stage_name, {}).get("status") == "completed"
    
    def _save(self) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text(
            json.dumps({"stages": self.stages}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
