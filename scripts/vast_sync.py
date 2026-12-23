"""Bidirectional Windows <-> vast.ai MLOps state sync (stdlib-only + SSH + Docker Compose).

Pulls and pushes:
- ``mlruns/`` (portable SQLite DB + metadata using ``mlflow-artifacts:/`` URIs)
- ``mlartifacts/``
- ``airflow_logs/`` (on pull)
- ``data/processed/*/lineage_manifest.json`` (plus optional parquet & models)
- PostgreSQL Airflow metadata dump (``.sync_tmp/airflow_pg.sql``)

Note: Stop active vast.ai MLflow/Airflow services before the final pull before destroying an
instance so SQLite and log files are quiescent when ``tar`` archives them.

Safety guarantees on ``pull``:
1. Always snapshots local state into ``.backups/local_before_pull_<timestamp>/`` first.
2. Downloads the remote ``.tar.gz`` stream into a temporary staging file.
3. Validates full gzip/tar integrity and rejects tar-slip paths (``..``, leading ``/`` or ``\\``,
   Windows drive letters), symlinks, hardlinks, and special files BEFORE extracting anything.
4. Copies validated files into ``local_dir`` only after staging extraction succeeds completely.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

RunCmdFn = Callable[..., subprocess.CompletedProcess[bytes]]

_EXTRACT_CHUNK_BYTES = 64 * 1024
_NTFS_ILLEGAL_TRANSLATION = str.maketrans({ch: "_" for ch in ':<>"|?*'})
_SQLITE_SIDECARS = ("mlruns/mlflow.db-wal", "mlruns/mlflow.db-shm")


@dataclass(frozen=True)
class VastSyncConfig:
    """Configuration for pulling or pushing MLOps state with a vast.ai host."""

    host: str
    port: int = 22
    remote_dir: str = "/workspace/fine-tuning"
    local_dir: Path = Path(".")
    ssh_key: str | None = None
    include_parquet: bool = False
    include_models: bool = False
    docker_restore: bool = True
    allow_missing_pg: bool = False


def _read_local_pg_creds(local_dir: Path) -> tuple[str, str]:
    """Read local Postgres (user, db) from os.environ, then local_dir/.env, defaulting to airflow."""
    env_vals: dict[str, str] = {}
    env_path = Path(local_dir) / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            env_vals[key] = val

    pg_user = (os.environ.get("POSTGRES_USER") or env_vals.get("POSTGRES_USER") or "airflow").strip() or "airflow"
    pg_db = (os.environ.get("POSTGRES_DB") or env_vals.get("POSTGRES_DB") or "airflow").strip() or "airflow"
    return pg_user, pg_db


def _default_run_cmd(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, check=False, **kwargs)


def _decode_stderr(stderr: bytes | str | None) -> str:
    if stderr is None:
        return ""
    if isinstance(stderr, bytes):
        return stderr.decode("utf-8", errors="replace").strip()
    return str(stderr).strip()


def _build_ssh_base_cmd(cfg: VastSyncConfig) -> list[str]:
    cmd = ["ssh", "-p", str(cfg.port)]
    if cfg.ssh_key:
        cmd.extend(["-i", str(cfg.ssh_key)])
    cmd.append(cfg.host)
    return cmd


def _validate_tar_member(member: tarfile.TarInfo) -> None:
    """Reject unsafe archive entries (tar-slip, absolute paths, links, special files)."""
    if member.issym() or member.islnk():
        raise RuntimeError(f"Unsafe archive entry (symlink/hardlink rejected): {member.name}")
    if not (member.isfile() or member.isdir()):
        raise RuntimeError(f"Unsafe archive entry (unsupported file type): {member.name}")

    name = member.name
    if not name or "\x00" in name:
        raise RuntimeError(f"Unsafe archive member path: {name!r}")

    if name.startswith(("/", "\\")):
        raise RuntimeError(f"Unsafe archive member path (absolute path rejected): {name}")
    if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
        raise RuntimeError(f"Unsafe archive member path (absolute path rejected): {name}")
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        raise RuntimeError(f"Unsafe archive member path (drive path rejected): {name}")

    parts = name.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise RuntimeError(f"Unsafe archive member path (tar-slip detected): {name}")


def _is_windows() -> bool:
    return os.name == "nt"


def _sanitize_member_relpath(
    rel_parts: tuple[str, ...],
    *,
    ntfs: bool | None = None,
) -> tuple[str, ...]:
    """Sanitize NTFS-illegal characters (e.g. colons in Airflow ISO log paths) on Windows."""
    use_ntfs = _is_windows() if ntfs is None else ntfs
    if not use_ntfs or not rel_parts or rel_parts[0] != "airflow_logs":
        return rel_parts
    sanitized = tuple(part.translate(_NTFS_ILLEGAL_TRANSLATION) for part in rel_parts)
    if any(part in ("", ".", "..") for part in sanitized):
        raise RuntimeError(f"Unsafe archive member path after sanitization: {rel_parts!r}")
    return sanitized


def _extract_validated_tar_to_staging(archive_path: Path, staging_dir: Path) -> list[str]:
    """Validate gzip/tar integrity and safety of all entries before extracting to staging."""
    staging_root = staging_dir.resolve()
    extracted_paths: list[str] = []

    try:
        with tarfile.open(archive_path, mode="r:gz") as tf:
            members = tf.getmembers()
            for member in members:
                _validate_tar_member(member)

            # First pass: verify every member payload is fully readable without truncation/CRC error.
            for member in members:
                if member.isfile():
                    stream = tf.extractfile(member)
                    if stream is None:
                        raise RuntimeError(
                            f"Corrupted archive: unable to read member {member.name}"
                        )
                    with stream:
                        while stream.read(_EXTRACT_CHUNK_BYTES):
                            pass

            # Second pass: materialize regular files and directories under staging_root.
            for member in members:
                normalized_rel = member.name.replace("\\", "/")
                while normalized_rel.startswith("./"):
                    normalized_rel = normalized_rel[2:]
                if normalized_rel in ("", "."):
                    continue
                raw_parts = PurePosixPath(normalized_rel).parts
                safe_parts = _sanitize_member_relpath(raw_parts)
                rel_posix = PurePosixPath(*safe_parts)
                target = (staging_root / Path(*rel_posix.parts)).resolve()
                if not target.is_relative_to(staging_root):
                    raise RuntimeError(
                        f"Unsafe archive member path (escapes staging root): {member.name}"
                    )
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                stream = tf.extractfile(member)
                if stream is None:
                    raise RuntimeError(f"Corrupted archive: unable to extract {member.name}")
                with stream, target.open("wb") as out_f:
                    shutil.copyfileobj(stream, out_f)
                extracted_paths.append(rel_posix.as_posix())
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        raise RuntimeError(f"Invalid or corrupted tar.gz archive: {exc}") from exc

    return sorted(extracted_paths)


def _copy_staging_into_local(staging_dir: Path, local_dir: Path, rel_paths: list[str]) -> None:
    local_root = local_dir.resolve()
    rel_set = set(rel_paths)

    for rel_str in rel_paths:
        rel_posix = PurePosixPath(rel_str)
        src = staging_dir / Path(*rel_posix.parts)
        dst = (local_root / Path(*rel_posix.parts)).resolve()
        if not dst.is_relative_to(local_root):
            raise RuntimeError(f"Unsafe destination path (escapes local_dir): {rel_str}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Remove stale local SQLite WAL/SHM sidecars when replacing mlflow.db without matching sidecars.
    if "mlruns/mlflow.db" in rel_set:
        for sidecar_rel in _SQLITE_SIDECARS:
            if sidecar_rel not in rel_set:
                sidecar_path = local_root / Path(*PurePosixPath(sidecar_rel).parts)
                sidecar_path.unlink(missing_ok=True)


def backup_local_state(
    local_dir: Path,
    backup_root: Path | None = None,
    run_cmd: Callable[..., Any] | None = None,
) -> Path:
    """Snapshot local MLflow DB, lineage manifests, and best-effort Postgres dump."""
    local_path = Path(local_dir)
    root = Path(backup_root) if backup_root is not None else local_path / ".backups"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = root / f"local_before_pull_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot local MLflow SQLite DB (and WAL/SHM sidecars if present)
    for db_name in ("mlflow.db", "mlflow.db-wal", "mlflow.db-shm"):
        db_src = local_path / "mlruns" / db_name
        if db_src.is_file():
            db_dst = backup_dir / "mlruns" / db_name
            db_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(db_src, db_dst)

    # Snapshot lineage manifests across all processed versions
    processed_dir = local_path / "data" / "processed"
    if processed_dir.is_dir():
        for manifest in sorted(processed_dir.glob("*/lineage_manifest.json")):
            rel = manifest.relative_to(local_path)
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest, dst)

    # Best-effort PostgreSQL dump if Docker Compose Postgres service is running
    pg_user, pg_db = _read_local_pg_creds(local_path)
    runner = run_cmd or _default_run_cmd
    try:
        dump_res = runner(
            ["docker", "compose", "exec", "-T", "postgres", "pg_dump", "-U", pg_user, pg_db],
            cwd=str(local_path),
            capture_output=True,
        )
        if dump_res.returncode == 0 and isinstance(dump_res.stdout, bytes) and dump_res.stdout:
            (backup_dir / "airflow_pg.sql").write_bytes(dump_res.stdout)
    except (OSError, subprocess.SubprocessError):
        pass

    return backup_dir


def _build_remote_pull_command(cfg: VastSyncConfig) -> str:
    quoted_remote = shlex.quote(cfg.remote_dir)
    if cfg.allow_missing_pg:
        pg_dump_line = (
            'PGPASSWORD="${POSTGRES_PASSWORD:-airflow}" '
            "pg_dump --clean --if-exists --no-owner "
            '-U "${POSTGRES_USER:-airflow}" -h 127.0.0.1 '
            '"${POSTGRES_DB:-airflow}" > .sync_tmp/airflow_pg.sql '
            '|| { echo "WARNING: pg_dump failed; continuing without Postgres dump (--allow-missing-pg)" >&2; '
            "rm -f .sync_tmp/airflow_pg.sql; }"
        )
    else:
        pg_dump_line = (
            'PGPASSWORD="${POSTGRES_PASSWORD:-airflow}" '
            "pg_dump --clean --if-exists --no-owner "
            '-U "${POSTGRES_USER:-airflow}" -h 127.0.0.1 '
            '"${POSTGRES_DB:-airflow}" > .sync_tmp/airflow_pg.sql '
            '|| { echo "ERROR: pg_dump failed; aborting pull (use --allow-missing-pg to override)" >&2; '
            "exit 1; }"
        )
    lines = [
        f"cd {quoted_remote} || exit 1",
        "if [ -f .env ]; then set -a; source <(sed 's/\\r$//' .env); set +a; fi",
        "trap 'rm -rf .sync_tmp' EXIT",
        "mkdir -p .sync_tmp",
        pg_dump_line,
        "ITEMS=()",
        "for p in mlruns mlartifacts airflow_logs .sync_tmp/airflow_pg.sql; do",
        '  [ -e "$p" ] && ITEMS+=("$p")',
        "done",
        (
            "for p in data/processed/*/lineage_manifest.json "
            "data/processed/Abadon_data_preprocess_*/quality_report.json "
            "data/processed/Abadon_data_preprocess_*/ml/feature_pipeline_summary.json "
            "data/processed/Abadon_data_preprocess_*/ml/latest_eval_metrics.json "
            "data/processed/Abadon_data_preprocess_*/llm/llm_eval_metrics.json; do"
        ),
        '  [ -f "$p" ] && ITEMS+=("$p")',
        "done",
    ]
    if cfg.include_parquet:
        lines.extend(
            [
                "for p in data/processed/Abadon_data_preprocess_*/ml/*.parquet "
                "data/processed/Abadon_data_preprocess_*/llm/*.jsonl; do",
                '  [ -f "$p" ] && ITEMS+=("$p")',
                "done",
            ]
        )
    if cfg.include_models:
        lines.append('[ -d models ] && ITEMS+=("models")')
    lines.extend(
        [
            'if [ "${#ITEMS[@]}" -eq 0 ]; then echo "No state files to pull" >&2; exit 1; fi',
            'tar czf - "${ITEMS[@]}"',
        ]
    )
    return "\n".join(lines)


def pull_from_vast(
    cfg: VastSyncConfig,
    run_cmd: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Pull MLOps state from vast.ai into ``cfg.local_dir`` safely with pre-pull backup."""
    local_dir = Path(cfg.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    runner = run_cmd or _default_run_cmd

    # Step 1: Always back up local state BEFORE attempting any remote download or mutation.
    backup_dir = backup_local_state(local_dir, run_cmd=runner)

    # Step 2: Stream remote .tar.gz archive directly into a staging temp file.
    ssh_cmd = [*_build_ssh_base_cmd(cfg), _build_remote_pull_command(cfg)]
    with tempfile.TemporaryDirectory(prefix="vast_sync_pull_") as tmp_root:
        tmp_path = Path(tmp_root)
        archive_path = tmp_path / "remote_state.tar.gz"
        staging_dir = tmp_path / "extracted"
        staging_dir.mkdir(parents=True, exist_ok=True)

        if run_cmd is None:
            with archive_path.open("wb") as archive_fh:
                ssh_res = subprocess.run(
                    ssh_cmd,
                    stdout=archive_fh,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if ssh_res.returncode != 0:
                raise RuntimeError(
                    f"SSH pull failed (exit {ssh_res.returncode}): "
                    f"{_decode_stderr(ssh_res.stderr)}"
                )
            if archive_path.stat().st_size == 0:
                raise RuntimeError("SSH pull returned an empty archive stream")
        else:
            ssh_res = run_cmd(ssh_cmd, capture_output=True)
            if ssh_res.returncode != 0:
                raise RuntimeError(
                    f"SSH pull failed (exit {ssh_res.returncode}): "
                    f"{_decode_stderr(ssh_res.stderr)}"
                )
            payload = ssh_res.stdout
            if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:
                raise RuntimeError("SSH pull returned an empty archive stream")
            archive_path.write_bytes(bytes(payload))

        # Step 3: Validate integrity & paths and extract into the isolated staging directory.
        extracted_files = _extract_validated_tar_to_staging(archive_path, staging_dir)

        pg_restored = False
        docker_restarted = False
        if not cfg.docker_restore:
            # Step 4: Promote validated files directly when Docker restore is disabled.
            _copy_staging_into_local(staging_dir, local_dir, extracted_files)
        else:
            # Step 4 (safe Docker sequence): stop services -> ensure postgres up -> promote files
            # (cleaning stale SQLite sidecars) -> restore Postgres -> clean .sync_tmp -> start services.
            stop_res = runner(
                ["docker", "compose", "stop", "mlflow", "airflow"],
                cwd=str(local_dir),
                capture_output=True,
            )
            if stop_res.returncode != 0:
                raise RuntimeError(
                    f"Docker service stop failed (exit {stop_res.returncode}): "
                    f"{_decode_stderr(stop_res.stderr)}"
                )

            pg_up_res = runner(
                ["docker", "compose", "up", "-d", "--wait", "postgres"],
                cwd=str(local_dir),
                capture_output=True,
            )
            if pg_up_res.returncode != 0:
                raise RuntimeError(
                    f"Docker Postgres startup failed (exit {pg_up_res.returncode}): "
                    f"{_decode_stderr(pg_up_res.stderr)}"
                )

            _copy_staging_into_local(staging_dir, local_dir, extracted_files)

            pg_user, pg_db = _read_local_pg_creds(local_dir)
            sync_tmp_dir = local_dir / ".sync_tmp"
            sql_dump_path = sync_tmp_dir / "airflow_pg.sql"
            psql_cmd = [
                "docker",
                "compose",
                "exec",
                "-T",
                "postgres",
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-U",
                pg_user,
                "-d",
                pg_db,
            ]
            try:
                if sql_dump_path.is_file():
                    if run_cmd is None:
                        with sql_dump_path.open("rb") as sql_fh:
                            psql_res = subprocess.run(
                                psql_cmd,
                                stdin=sql_fh,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                cwd=str(local_dir),
                                check=False,
                            )
                    else:
                        psql_res = run_cmd(
                            psql_cmd,
                            input=sql_dump_path.read_bytes(),
                            cwd=str(local_dir),
                            capture_output=True,
                        )
                    if psql_res.returncode != 0:
                        raise RuntimeError(
                            f"Postgres restore failed (exit {psql_res.returncode}): "
                            f"{_decode_stderr(psql_res.stderr)}"
                        )
                    pg_restored = True
            finally:
                if sync_tmp_dir.exists():
                    shutil.rmtree(sync_tmp_dir)

            up_res = runner(
                ["docker", "compose", "up", "-d", "mlflow", "airflow"],
                cwd=str(local_dir),
                capture_output=True,
            )
            if up_res.returncode != 0:
                raise RuntimeError(
                    f"Docker service start failed (exit {up_res.returncode}): "
                    f"{_decode_stderr(up_res.stderr)}"
                )
            docker_restarted = True

    return {
        "status": "pulled",
        "host": cfg.host,
        "port": cfg.port,
        "remote_dir": cfg.remote_dir,
        "backup_dir": str(backup_dir),
        "extracted_files": extracted_files,
        "file_count": len(extracted_files),
        "pg_restored": pg_restored,
        "docker_restarted": docker_restarted,
    }


def _collect_push_files(
    local_dir: Path,
    include_parquet: bool,
    include_models: bool,
) -> list[Path]:
    files: list[Path] = []
    for folder_name in ("mlruns", "mlartifacts"):
        folder = local_dir / folder_name
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    files.append(path)

    processed_dir = local_dir / "data" / "processed"
    if processed_dir.is_dir():
        files.extend(sorted(p for p in processed_dir.glob("*/lineage_manifest.json") if p.is_file()))
        if include_parquet:
            files.extend(
                sorted(
                    p
                    for p in processed_dir.glob("Abadon_data_preprocess_*/ml/*.parquet")
                    if p.is_file()
                )
            )
            files.extend(
                sorted(
                    p
                    for p in processed_dir.glob("Abadon_data_preprocess_*/llm/*.jsonl")
                    if p.is_file()
                )
            )

    if include_models:
        models_dir = local_dir / "models"
        if models_dir.is_dir():
            files.extend(sorted(p for p in models_dir.rglob("*") if p.is_file()))

    # Deduplicate while preserving deterministic order
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _write_push_bundle(
    bundle_path: Path,
    local_dir: Path,
    include_parquet: bool,
    include_models: bool,
    run_cmd: Callable[..., Any] | None,
) -> list[str]:
    local_files = _collect_push_files(local_dir, include_parquet, include_models)
    included: list[str] = []
    pg_user, pg_db = _read_local_pg_creds(local_dir)
    pg_dump_cmd = [
        "docker",
        "compose",
        "exec",
        "-T",
        "postgres",
        "pg_dump",
        "--clean",
        "--if-exists",
        "--no-owner",
        "-U",
        pg_user,
        pg_db,
    ]

    with tempfile.TemporaryDirectory(prefix="vast_sync_pg_") as pg_tmp:
        pg_dump_path = Path(pg_tmp) / "airflow_pg.sql"
        has_pg_dump = False
        try:
            if run_cmd is None:
                with pg_dump_path.open("wb") as dump_fh:
                    dump_res = subprocess.run(
                        pg_dump_cmd,
                        stdout=dump_fh,
                        stderr=subprocess.PIPE,
                        cwd=str(local_dir),
                        check=False,
                    )
                has_pg_dump = dump_res.returncode == 0 and pg_dump_path.stat().st_size > 0
            else:
                dump_res = run_cmd(pg_dump_cmd, cwd=str(local_dir), capture_output=True)
                if (
                    dump_res.returncode == 0
                    and isinstance(dump_res.stdout, bytes)
                    and dump_res.stdout
                ):
                    pg_dump_path.write_bytes(dump_res.stdout)
                    has_pg_dump = True
        except (OSError, subprocess.SubprocessError):
            has_pg_dump = False

        with tarfile.open(bundle_path, mode="w:gz") as tf:
            for file_path in local_files:
                arcname = file_path.relative_to(local_dir).as_posix()
                tf.add(file_path, arcname=arcname, recursive=False)
                included.append(arcname)

            if has_pg_dump:
                tf.add(pg_dump_path, arcname=".sync_tmp/airflow_pg.sql", recursive=False)
                included.append(".sync_tmp/airflow_pg.sql")

    return sorted(included)


def push_to_vast(
    cfg: VastSyncConfig,
    run_cmd: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Bundle local MLOps state as ``.tar.gz`` on disk and stream it to vast.ai over SSH."""
    local_dir = Path(cfg.local_dir)
    quoted_remote = shlex.quote(cfg.remote_dir)
    remote_cmd = f"mkdir -p {quoted_remote} && tar xzf - -C {quoted_remote}"
    ssh_cmd = [*_build_ssh_base_cmd(cfg), remote_cmd]

    with tempfile.TemporaryDirectory(prefix="vast_sync_push_") as tmp_root:
        bundle_path = Path(tmp_root) / "push_bundle.tar.gz"
        included_files = _write_push_bundle(
            bundle_path=bundle_path,
            local_dir=local_dir,
            include_parquet=cfg.include_parquet,
            include_models=cfg.include_models,
            run_cmd=run_cmd,
        )
        archive_size = bundle_path.stat().st_size

        if run_cmd is None:
            with bundle_path.open("rb") as bundle_fh:
                ssh_res = subprocess.run(
                    ssh_cmd,
                    stdin=bundle_fh,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
        else:
            ssh_res = run_cmd(ssh_cmd, input=bundle_path.read_bytes(), capture_output=True)

        if ssh_res.returncode != 0:
            raise RuntimeError(
                f"SSH push failed (exit {ssh_res.returncode}): {_decode_stderr(ssh_res.stderr)}"
            )

    return {
        "status": "pushed",
        "host": cfg.host,
        "port": cfg.port,
        "remote_dir": cfg.remote_dir,
        "included_files": included_files,
        "file_count": len(included_files),
        "archive_bytes": archive_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bidirectional MLOps state sync between Windows Docker and vast.ai over SSH."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pull_parser = subparsers.add_parser("pull", help="Pull MLOps state from vast.ai to local.")
    pull_parser.add_argument("--host", required=True, help="SSH host (e.g. root@1.2.3.4).")
    pull_parser.add_argument("--port", type=int, default=22, help="SSH port.")
    pull_parser.add_argument(
        "--remote-dir",
        default="/workspace/fine-tuning",
        help="Remote repository path on vast.ai.",
    )
    pull_parser.add_argument("--local-dir", type=Path, default=Path("."), help="Local repo root.")
    pull_parser.add_argument("--ssh-key", default=None, help="Optional SSH private key path.")
    pull_parser.add_argument(
        "--include-parquet",
        action="store_true",
        help="Also pull processed parquet files under Abadon_data_preprocess_*.",
    )
    pull_parser.add_argument(
        "--include-models",
        action="store_true",
        help="Also pull trained model artifacts under models/.",
    )
    pull_parser.add_argument(
        "--no-docker-restore",
        action="store_true",
        help="Skip local Docker Postgres restore and service restarts after extraction.",
    )
    pull_parser.add_argument(
        "--allow-missing-pg",
        action="store_true",
        help="Warn and continue if remote pg_dump fails instead of aborting pull.",
    )

    push_parser = subparsers.add_parser("push", help="Push local MLOps state to vast.ai.")
    push_parser.add_argument("--host", required=True, help="SSH host (e.g. root@1.2.3.4).")
    push_parser.add_argument("--port", type=int, default=22, help="SSH port.")
    push_parser.add_argument(
        "--remote-dir",
        default="/workspace/fine-tuning",
        help="Remote repository path on vast.ai.",
    )
    push_parser.add_argument("--local-dir", type=Path, default=Path("."), help="Local repo root.")
    push_parser.add_argument("--ssh-key", default=None, help="Optional SSH private key path.")
    push_parser.add_argument(
        "--include-parquet",
        action="store_true",
        help="Also push processed parquet files under data/processed/*.",
    )
    push_parser.add_argument(
        "--include-models",
        action="store_true",
        help="Also push trained model artifacts under models/.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = VastSyncConfig(
        host=args.host,
        port=args.port,
        remote_dir=args.remote_dir,
        local_dir=args.local_dir,
        ssh_key=args.ssh_key,
        include_parquet=args.include_parquet,
        include_models=args.include_models,
        docker_restore=not getattr(args, "no_docker_restore", False),
        allow_missing_pg=getattr(args, "allow_missing_pg", False),
    )

    if args.command == "pull":
        result = pull_from_vast(cfg)
    else:
        result = push_to_vast(cfg)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
