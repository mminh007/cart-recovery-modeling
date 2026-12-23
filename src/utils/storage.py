"""Cloud-ready storage & tabular I/O abstraction (Local/GDrive Phase 1 -> S3/GCS Phase 2)."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StorageConfig:
    """Unified storage configuration driven by environment variables."""

    backend: str = "local"  # "local" | "gdrive" | "s3" | "gcs"
    data_root: str = "./data"
    gdrive_root: str = "/content/drive/MyDrive/cart-abandonment"
    s3_bucket_uri: str = ""
    gcs_bucket_uri: str = ""

    def resolve_uri(self, relative_path: str) -> str:
        """Resolve a dataset relative path (e.g. 'processed/ml/intent_train.parquet') to URI."""
        clean_rel = relative_path.lstrip("/\\").replace("\\", "/")
        if self.backend == "s3" and self.s3_bucket_uri:
            return f"{self.s3_bucket_uri.rstrip('/')}/{clean_rel}"
        if self.backend == "gcs" and self.gcs_bucket_uri:
            return f"{self.gcs_bucket_uri.rstrip('/')}/{clean_rel}"
        if self.backend == "gdrive":
            return str(Path(self.gdrive_root) / clean_rel)
        return str(Path(self.data_root) / clean_rel)

    def checkpoint_dir(self, subdir: str = "checkpoints") -> Path:
        """Return the local or Google Drive directory used for pipeline checkpoints."""
        root = Path(self.gdrive_root) if self.backend == "gdrive" else Path(self.data_root)
        return root / subdir

    def checkpoint_exists(self, name: str, subdir: str = "checkpoints") -> bool:
        return checkpoint_exists(name, self.checkpoint_dir(subdir))

    def save_checkpoint(
        self, name: str, payload: dict[str, Any], subdir: str = "checkpoints"
    ) -> Path:
        return save_checkpoint(name, payload, self.checkpoint_dir(subdir))

    def load_checkpoint(self, name: str, subdir: str = "checkpoints") -> dict[str, Any]:
        return load_checkpoint(name, self.checkpoint_dir(subdir))


def get_storage_config() -> StorageConfig:
    """Build StorageConfig from current environment variables."""
    return StorageConfig(
        backend=os.getenv("STORAGE_BACKEND", "local").lower(),
        data_root=os.getenv("DATA_ROOT", "./data"),
        gdrive_root=os.getenv("GDRIVE_ROOT", "/content/drive/MyDrive/cart-abandonment"),
        s3_bucket_uri=os.getenv("S3_BUCKET_URI", ""),
        gcs_bucket_uri=os.getenv("GCS_BUCKET_URI", ""),
    )


def _checkpoint_path(name: str, checkpoint_dir: str | Path) -> Path:
    if not name or "/" in name or "\\" in name or ".." in name or Path(name).name != name:
        raise ValueError(f"Invalid checkpoint name: {name!r}")
    filename = name if name.endswith(".json") else f"{name}.json"
    return Path(checkpoint_dir) / filename


def checkpoint_exists(name: str, checkpoint_dir: str | Path) -> bool:
    """Check whether a named JSON checkpoint exists in checkpoint_dir."""
    return _checkpoint_path(name, checkpoint_dir).exists()


def save_checkpoint(
    name: str, payload: dict[str, Any], checkpoint_dir: str | Path
) -> Path:
    """Persist a JSON checkpoint atomically with a UTC timestamp."""
    target = _checkpoint_path(name, checkpoint_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    enriched = {
        **payload,
        "_saved_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_path = target.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(target)
    return target


def load_checkpoint(name: str, checkpoint_dir: str | Path) -> dict[str, Any]:
    """Load a named JSON checkpoint from checkpoint_dir."""
    target = _checkpoint_path(name, checkpoint_dir)
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint not found: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def write_tabular_records(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write tabular records to Parquet (when pandas+pyarrow available) with JSONL sidecar fallback.

    In Cloud/Docker/Colab environments with pyarrow installed, writes native Apache Parquet.
    In lightweight local environments without pyarrow, writes structured JSON-lines records
    into the target file (with magic header marker) so downstream readers & tests remain lossless.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        import pandas as pd  # type: ignore[import-untyped]

        df = pd.DataFrame(records)
        df.to_parquet(target, index=False)
        return target
    except ImportError:
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("# FORMAT:JSONL_FALLBACK\n")
            for row in records:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return target


def read_tabular_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Read tabular records from Parquet (via pandas) or JSONL fallback / CSV."""
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Tabular file not found: {source}")

    with source.open("rb") as fb:
        head = fb.read(24)

    if head.startswith(b"# FORMAT:JSONL_FALLBACK"):
        rows: list[dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx == 0:
                    continue
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    try:
        import pandas as pd  # type: ignore[import-untyped]

        df = pd.read_parquet(source)
        return df.to_dict(orient="records")
    except ImportError:
        import duckdb  # type: ignore[import-not-found]

        con = duckdb.connect()
        try:
            rel = con.execute("SELECT * FROM read_parquet(?)", [str(source)])
            cols = [d[0] for d in rel.description]
            return [dict(zip(cols, row)) for row in rel.fetchall()]
        finally:
            con.close()


def read_tabular_dataframe(
    input_path: str | Path,
    columns: list[str] | None = None,
) -> Any:
    """Read tabular data directly as a DataFrame (zero list[dict] on Parquet when pandas exists).

    For ``.parquet`` files: returns ``pd.read_parquet(source, columns=columns)`` when ``pandas``
    is installed; falls back cleanly to ``read_tabular_records(source)`` (DuckDB-backed)
    projected to ``columns`` when ``pandas`` raises ``ImportError``.
    For ``# FORMAT:JSONL_FALLBACK`` or ``.csv`` files: reads via ``read_tabular_records(source)``,
    projects keys to ``columns`` if provided, and wraps in ``pd.DataFrame`` when ``pandas`` is
    importable (otherwise returns the projected ``list[dict]``).
    """
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Tabular file not found: {source}")

    with source.open("rb") as fb:
        head = fb.read(24)

    if head.startswith(b"# FORMAT:JSONL_FALLBACK") or source.suffix.lower() == ".csv":
        rows = read_tabular_records(source)
        if columns is not None:
            rows = [{c: r[c] for c in columns if c in r} for r in rows]
        try:
            import pandas as pd  # type: ignore[import-untyped]

            return pd.DataFrame(rows)
        except ImportError:
            return rows

    try:
        import pandas as pd  # type: ignore[import-untyped]

        return pd.read_parquet(source, columns=columns)
    except ImportError:
        rows = read_tabular_records(source)
        if columns is not None:
            rows = [{c: r[c] for c in columns if c in r} for r in rows]
        return rows


def count_tabular_records(input_path: str | Path) -> int:
    """Count rows in a Parquet/JSONL-fallback/CSV file without loading all rows into dicts."""
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Tabular file not found: {source}")

    with source.open("rb") as fb:
        head = fb.read(24)

    if head.startswith(b"# FORMAT:JSONL_FALLBACK"):
        count = 0
        with source.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx > 0 and line.strip():
                    count += 1
        return count

    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as fh:
            return sum(1 for _ in csv.DictReader(fh))

    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        return int(pq.read_metadata(source).num_rows)
    except ImportError:
        try:
            import pandas as pd  # type: ignore[import-untyped]

            return int(len(pd.read_parquet(source)))
        except ImportError:
            import duckdb  # type: ignore[import-not-found]

            con = duckdb.connect()
            try:
                return int(
                    con.execute(
                        "SELECT COUNT(*) FROM read_parquet(?)", [str(source)]
                    ).fetchone()[0]
                )
            finally:
                con.close()
