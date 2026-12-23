"""Unit tests for vast.ai MLOps bootstrap script and bidirectional state sync."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts.vast_sync import (
    VastSyncConfig,
    _build_remote_pull_command,
    _sanitize_member_relpath,
    backup_local_state,
    pull_from_vast,
    push_to_vast,
)


def _build_fake_remote_tar_bytes(extra_files: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        files = {
            ".sync_tmp/airflow_pg.sql": b"-- PostgreSQL dump\nSELECT 1;\n",
            "mlruns/mlflow.db": b"SQLITE_V1_AND_V2",
            "mlartifacts/1/meta.json": b'{"ok": true}',
            "airflow_logs/dag_id=cart_abandon_ml_training/run.log": b"task succeeded",
            "data/processed/Abadon_data_preprocess_v1/lineage_manifest.json": (
                b'{"preprocess_version": "Abadon_data_preprocess_v1"}'
            ),
        }
        if extra_files:
            files.update(extra_files)
        for rel, data in files.items():
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_vast_sync_backs_up_local_state_and_aborts_on_corrupt_stream(tmp_path: Path) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"ORIGINAL_LOCAL_DB")

    def _corrupt_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=b"NOT_A_VALID_TAR_GZ", stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"docker not running")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    with pytest.raises(RuntimeError, match="archive"):
        pull_from_vast(cfg, run_cmd=_corrupt_runner)

    # Original local DB must remain untouched AND backed up!
    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"ORIGINAL_LOCAL_DB"
    backups = list((tmp_path / ".backups").glob("local_before_pull_*"))
    assert len(backups) == 1
    assert (backups[0] / "mlruns" / "mlflow.db").read_bytes() == b"ORIGINAL_LOCAL_DB"


def test_vast_sync_aborts_on_truncated_gzip_stream(tmp_path: Path) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"ORIGINAL_LOCAL_DB")
    truncated = _build_fake_remote_tar_bytes()[:40]

    def _truncated_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=truncated, stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"docker not running")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    with pytest.raises(RuntimeError, match="archive"):
        pull_from_vast(cfg, run_cmd=_truncated_runner)

    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"ORIGINAL_LOCAL_DB"
    backups = list((tmp_path / ".backups").glob("local_before_pull_*"))
    assert len(backups) == 1


@pytest.mark.parametrize(
    "bad_name",
    [
        "../../evil.txt",
        "/etc/passwd",
        r"..\..\evil.txt",
        "C:/Windows/System32/evil.txt",
    ],
)
def test_vast_sync_rejects_tar_slip_paths_and_extracts_nothing(
    tmp_path: Path,
    bad_name: str,
) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"KEEP_ME")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        safe_data = b"NEW_DB"
        safe_info = tarfile.TarInfo(name="mlruns/mlflow.db")
        safe_info.size = len(safe_data)
        tf.addfile(safe_info, io.BytesIO(safe_data))

        bad_data = b"PWNED"
        bad_info = tarfile.TarInfo(name=bad_name)
        bad_info.size = len(bad_data)
        tf.addfile(bad_info, io.BytesIO(bad_data))
    malicious_bytes = buf.getvalue()

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=malicious_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"docker not running")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    with pytest.raises((ValueError, RuntimeError)):
        pull_from_vast(cfg, run_cmd=_runner)

    # Nothing extracted: original DB stays intact and sibling evil.txt is absent
    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"KEEP_ME"
    assert not (tmp_path.parent / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_vast_sync_rejects_symlinks_and_hardlinks(tmp_path: Path, link_type: bytes) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"KEEP_ME")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        link_info = tarfile.TarInfo(name="mlruns/link_escape")
        link_info.type = link_type
        link_info.linkname = "/etc/passwd"
        tf.addfile(link_info)
    tar_bytes = buf.getvalue()

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    with pytest.raises((ValueError, RuntimeError)):
        pull_from_vast(cfg, run_cmd=_runner)

    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"KEEP_ME"
    assert not (tmp_path / "mlruns" / "link_escape").exists()


def test_vast_sync_pull_extracts_mlflow_logs_and_lineage(tmp_path: Path) -> None:
    tar_bytes = _build_fake_remote_tar_bytes()

    def _ok_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    res = pull_from_vast(cfg, run_cmd=_ok_runner)
    assert res["status"] == "pulled"
    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"SQLITE_V1_AND_V2"
    assert (tmp_path / "airflow_logs" / "dag_id=cart_abandon_ml_training" / "run.log").exists()
    assert (
        tmp_path / "data" / "processed" / "Abadon_data_preprocess_v1" / "lineage_manifest.json"
    ).exists()


def test_vast_sync_pull_with_docker_restore_runs_psql_cleans_tmp_and_restarts(
    tmp_path: Path,
) -> None:
    tar_bytes = _build_fake_remote_tar_bytes()
    recorded: list[tuple[list[str], object]] = []

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        recorded.append((cmd, kwargs.get("input")))
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        if "pg_dump" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"-- old dump\n", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=True)
    res = pull_from_vast(cfg, run_cmd=_runner)

    assert res["status"] == "pulled"
    assert res["pg_restored"] is True
    assert res["docker_restarted"] is True
    assert not (tmp_path / ".sync_tmp").exists()

    psql_calls = [c for c in recorded if "psql" in c[0]]
    assert len(psql_calls) == 1
    assert psql_calls[0][1] == b"-- PostgreSQL dump\nSELECT 1;\n"

    docker_cmds = [c[0] for c in recorded if c[0][0] == "docker" and "pg_dump" not in c[0]]
    stop_idx = next(i for i, cmd in enumerate(docker_cmds) if cmd[:3] == ["docker", "compose", "stop"])
    pg_up_idx = next(
        i
        for i, cmd in enumerate(docker_cmds)
        if cmd[:5] == ["docker", "compose", "up", "-d", "--wait"] and "postgres" in cmd
    )
    psql_idx = next(i for i, cmd in enumerate(docker_cmds) if "psql" in cmd)
    app_up_idx = next(
        i
        for i, cmd in enumerate(docker_cmds)
        if cmd[:4] == ["docker", "compose", "up", "-d"] and "mlflow" in cmd and "airflow" in cmd
    )
    assert stop_idx < pg_up_idx < psql_idx < app_up_idx
    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"SQLITE_V1_AND_V2"


def test_vast_sync_pull_handles_ssh_failure_and_keeps_local_backup(tmp_path: Path) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"SAFE_LOCAL_DB")

    def _fail_ssh(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 255, stdout=b"", stderr=b"Connection reset")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"no docker")

    cfg = VastSyncConfig(
        host="root@1.2.3.4",
        port=41234,
        remote_dir="/workspace/my repo/fine-tuning",
        local_dir=tmp_path,
        ssh_key="~/.ssh/vast_key",
        docker_restore=False,
    )
    with pytest.raises(RuntimeError, match="SSH pull failed"):
        pull_from_vast(cfg, run_cmd=_fail_ssh)

    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"SAFE_LOCAL_DB"
    backups = list((tmp_path / ".backups").glob("local_before_pull_*"))
    assert len(backups) == 1
    assert (backups[0] / "mlruns" / "mlflow.db").read_bytes() == b"SAFE_LOCAL_DB"


def test_backup_local_state_snapshots_db_lineage_and_pg_dump(tmp_path: Path) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"LOCAL_DB")
    manifest_dir = tmp_path / "data" / "processed" / "Abadon_data_preprocess_v2"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "lineage_manifest.json").write_text('{"v": 2}', encoding="utf-8")

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if "pg_dump" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"-- pg backup", stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    backup_dir = backup_local_state(tmp_path, run_cmd=_runner)
    assert backup_dir.exists()
    assert backup_dir.name.startswith("local_before_pull_")
    assert (backup_dir / "mlruns" / "mlflow.db").read_bytes() == b"LOCAL_DB"
    assert (
        backup_dir / "data" / "processed" / "Abadon_data_preprocess_v2" / "lineage_manifest.json"
    ).read_text(encoding="utf-8") == '{"v": 2}'
    assert (backup_dir / "airflow_pg.sql").read_bytes() == b"-- pg backup"


def test_push_to_vast_streams_valid_tar_with_mlflow_and_lineage(tmp_path: Path) -> None:
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "mlruns" / "mlflow.db").write_bytes(b"PUSHED_SQLITE")
    (tmp_path / "mlartifacts" / "1").mkdir(parents=True)
    (tmp_path / "mlartifacts" / "1" / "meta.json").write_text('{"pushed": true}', encoding="utf-8")
    manifest_dir = tmp_path / "data" / "processed" / "Abadon_data_preprocess_v1"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "lineage_manifest.json").write_text('{"version": "v1"}', encoding="utf-8")

    captured: dict[str, object] = {}

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            captured["cmd"] = cmd
            captured["input"] = kwargs.get("input")
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        if "pg_dump" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"-- pg push dump\n", stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(
        host="root@1.2.3.4",
        port=41234,
        remote_dir="/workspace/fine-tuning",
        local_dir=tmp_path,
        ssh_key="C:/keys/id_ed25519",
    )
    res = push_to_vast(cfg, run_cmd=_runner)

    assert res["status"] == "pushed"
    ssh_cmd = captured["cmd"]
    assert isinstance(ssh_cmd, list)
    assert ssh_cmd[:5] == ["ssh", "-p", "41234", "-i", "C:/keys/id_ed25519"]
    assert "root@1.2.3.4" in ssh_cmd
    assert "mkdir -p /workspace/fine-tuning && tar xzf - -C /workspace/fine-tuning" in ssh_cmd[-1]

    payload = captured["input"]
    assert isinstance(payload, bytes)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
        names = set(tf.getnames())
        assert "mlruns/mlflow.db" in names
        assert "mlartifacts/1/meta.json" in names
        assert "data/processed/Abadon_data_preprocess_v1/lineage_manifest.json" in names
        assert ".sync_tmp/airflow_pg.sql" in names
        extracted_db = tf.extractfile("mlruns/mlflow.db")
        assert extracted_db is not None
        assert extracted_db.read() == b"PUSHED_SQLITE"


def test_vast_sync_cli_help() -> None:
    res = subprocess.run(
        [sys.executable, "scripts/vast_sync.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "pull" in res.stdout
    assert "push" in res.stdout


def test_vast_mlops_up_script_binds_localhost_and_serves_artifacts() -> None:
    raw = Path("scripts/vast_mlops_up.sh").read_bytes()
    assert b"\r\n" not in raw, "vast_mlops_up.sh must use LF line endings"
    script = raw.decode("utf-8")
    assert "--serve-artifacts" in script
    assert "127.0.0.1" in script
    assert "8081" in script
    assert "5000" in script
    assert "5432" in script
    assert "REPO_DIR" in script
    assert "apache-airflow==2.8.1" in script
    assert "constraints-2.8.1/constraints-${PY_VER}.txt" in script
    assert "source <(sed 's/\\r$//' \"${REPO_DIR}/.env\")" in script
    assert "-L ${AIRFLOW_PORT}:127.0.0.1:${AIRFLOW_PORT}" in script
    assert "-L ${MLFLOW_PORT}:127.0.0.1:${MLFLOW_PORT}" in script

    # Airflow 2.8.1 webserver requires --hostname (not --host)
    webserver_section = script.split("airflow webserver", 1)[1].split("verify_pid_alive", 1)[0]
    assert "--hostname 127.0.0.1" in webserver_section
    assert "--host 127.0.0.1" not in webserver_section

    # Post-start health check verifies all 3 PIDs with kill -0 and prints log tail on failure
    assert "verify_pid_alive" in script
    assert "kill -0" in script
    assert "tail -n 50" in script

    # Restores pushed .sync_tmp/airflow_pg.sql before airflow db migrate
    restore_idx = script.index(".sync_tmp/airflow_pg.sql")
    migrate_idx = script.index("airflow db migrate")
    assert restore_idx < migrate_idx
    assert "psql -v ON_ERROR_STOP=1" in script
    assert 'rm -rf "${REPO_DIR}/.sync_tmp"' in script


def test_docker_compose_and_gitignore_align_with_vast_sync() -> None:
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "./airflow_logs:/opt/airflow/logs" in compose
    for env_key in (
        "REES46_ENGINE",
        "DUCKDB_MEMORY_LIMIT",
        "WANDB_API_KEY",
        "WANDB_PROJECT",
        "WANDB_ENTITY",
        "HF_TOKEN",
        "HF_MODEL_REPO_ID",
        "HF_DATASET_REPO_ID",
        "HF_PRIVATE",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
    ):
        assert env_key in compose

    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    for entry in (".backups/", "airflow_logs/", ".airflow_home/", ".sync_tmp/"):
        assert entry in gitignore


def test_remote_pull_command_is_valid_multiline_bash() -> None:
    cfg = VastSyncConfig(
        host="root@1.2.3.4",
        port=41234,
        remote_dir="/workspace/my repo/fine-tuning",
        include_parquet=True,
        include_models=True,
    )
    cmd = _build_remote_pull_command(cfg)
    assert "do ;" not in cmd
    assert "\n" in cmd
    assert "cd '/workspace/my repo/fine-tuning' || exit 1" in cmd
    assert "sed 's/\\r$//' .env" in cmd
    assert "--clean --if-exists --no-owner" in cmd
    assert "data/processed/Abadon_data_preprocess_*/ml/*.parquet" in cmd
    assert "data/processed/Abadon_data_preprocess_*/llm/*.jsonl" in cmd
    for meta_glob in (
        "data/processed/*/lineage_manifest.json",
        "data/processed/Abadon_data_preprocess_*/quality_report.json",
        "data/processed/Abadon_data_preprocess_*/ml/feature_pipeline_summary.json",
        "data/processed/Abadon_data_preprocess_*/ml/latest_eval_metrics.json",
        "data/processed/Abadon_data_preprocess_*/llm/llm_eval_metrics.json",
    ):
        assert meta_glob in cmd


def test_pull_sanitizes_airflow_iso_timestamp_colons_on_ntfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("scripts.vast_sync._is_windows", lambda: True)

    assert _sanitize_member_relpath(
        ("airflow_logs", "dag_id=d", "run_id=manual__2026-04-01T12:00:00+00:00", "1.log"),
        ntfs=True,
    ) == ("airflow_logs", "dag_id=d", "run_id=manual__2026-04-01T12_00_00+00_00", "1.log")
    assert _sanitize_member_relpath(
        ("airflow_logs", "dag_id=d", "run_id=manual__2026-04-01T12:00:00+00:00", "1.log"),
        ntfs=False,
    ) == ("airflow_logs", "dag_id=d", "run_id=manual__2026-04-01T12:00:00+00:00", "1.log")

    tar_bytes = _build_fake_remote_tar_bytes(
        {
            "airflow_logs/dag_id=cart_abandon_ml_training/"
            "run_id=manual__2026-04-01T12:00:00+00:00/1.log": b"airflow iso log"
        }
    )

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    res = pull_from_vast(cfg, run_cmd=_runner)
    assert res["status"] == "pulled"
    expected_log = (
        tmp_path
        / "airflow_logs"
        / "dag_id=cart_abandon_ml_training"
        / "run_id=manual__2026-04-01T12_00_00+00_00"
        / "1.log"
    )
    assert expected_log.read_bytes() == b"airflow iso log"


def test_pull_removes_stale_sqlite_wal_and_shm_sidecars_after_backup(tmp_path: Path) -> None:
    mlruns = tmp_path / "mlruns"
    mlruns.mkdir()
    (mlruns / "mlflow.db").write_bytes(b"OLD_DB")
    (mlruns / "mlflow.db-wal").write_bytes(b"STALE_WAL")
    (mlruns / "mlflow.db-shm").write_bytes(b"STALE_SHM")

    tar_bytes = _build_fake_remote_tar_bytes()

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=False)
    pull_from_vast(cfg, run_cmd=_runner)

    # New DB promoted and stale sidecars unlinked
    assert (mlruns / "mlflow.db").read_bytes() == b"SQLITE_V1_AND_V2"
    assert not (mlruns / "mlflow.db-wal").exists()
    assert not (mlruns / "mlflow.db-shm").exists()

    # Original DB + sidecars remain safely preserved in backup
    backups = list((tmp_path / ".backups").glob("local_before_pull_*"))
    assert len(backups) == 1
    assert (backups[0] / "mlruns" / "mlflow.db").read_bytes() == b"OLD_DB"
    assert (backups[0] / "mlruns" / "mlflow.db-wal").read_bytes() == b"STALE_WAL"
    assert (backups[0] / "mlruns" / "mlflow.db-shm").read_bytes() == b"STALE_SHM"


def test_pull_docker_restore_uses_on_error_stop(tmp_path: Path) -> None:
    tar_bytes = _build_fake_remote_tar_bytes()
    recorded: list[list[str]] = []

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        recorded.append(cmd)
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, local_dir=tmp_path, docker_restore=True)
    pull_from_vast(cfg, run_cmd=_runner)

    psql_calls = [cmd for cmd in recorded if "psql" in cmd]
    assert len(psql_calls) == 1
    assert "-v" in psql_calls[0]
    assert "ON_ERROR_STOP=1" in psql_calls[0]


def test_pull_and_push_default_runner_stream_via_file_handles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tar_bytes = _build_fake_remote_tar_bytes()
    pull_modes: list[tuple[str, bool]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh" and "tar czf -" in cmd[-1]:
            stdout_fh = kwargs.get("stdout")
            assert stdout_fh is not None and hasattr(stdout_fh, "write")
            stdout_fh.write(tar_bytes)
            pull_modes.append(("pull_ssh_stream", True))
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        if cmd[0] == "ssh" and "tar xzf -" in cmd[-1]:
            stdin_fh = kwargs.get("stdin")
            assert stdin_fh is not None and hasattr(stdin_fh, "read")
            data = stdin_fh.read()
            assert len(data) > 0
            pull_modes.append(("push_ssh_stream", True))
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"no docker")

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)

    pull_cfg = VastSyncConfig(
        host="root@1.2.3.4",
        port=41234,
        local_dir=tmp_path,
        docker_restore=False,
    )
    pull_res = pull_from_vast(pull_cfg)
    assert pull_res["status"] == "pulled"
    assert (tmp_path / "mlruns" / "mlflow.db").read_bytes() == b"SQLITE_V1_AND_V2"

    push_res = push_to_vast(pull_cfg)
    assert push_res["status"] == "pushed"
    assert ("pull_ssh_stream", True) in pull_modes
    assert ("push_ssh_stream", True) in pull_modes


def test_vast_mlops_up_uses_safe_psql_vars_and_pg_hba_regex() -> None:
    raw = Path("scripts/vast_mlops_up.sh").read_bytes()
    assert b"\r" not in raw
    script = raw.decode("utf-8")
    assert "runuser -u postgres -- psql -v ON_ERROR_STOP=1" in script
    assert ":'db_user'" in script
    assert ":'db_pass'" in script
    assert ":'db_name'" in script
    assert r"grep -qE '^[[:space:]]*host[[:space:]].*127\.0\.0\.1/32'" in script


def test_remote_pull_command_fails_on_pg_dump_error_unless_allowed() -> None:
    strict_cfg = VastSyncConfig(host="root@1.2.3.4", port=41234, remote_dir="/workspace/fine-tuning")
    strict_cmd = _build_remote_pull_command(strict_cfg)
    assert "2>/dev/null" not in strict_cmd
    assert "|| rm -f .sync_tmp/airflow_pg.sql" not in strict_cmd
    assert "exit 1" in strict_cmd
    assert "pg_dump failed; aborting pull" in strict_cmd

    lenient_cfg = VastSyncConfig(
        host="root@1.2.3.4",
        port=41234,
        remote_dir="/workspace/fine-tuning",
        allow_missing_pg=True,
    )
    lenient_cmd = _build_remote_pull_command(lenient_cfg)
    assert "WARNING: pg_dump failed" in lenient_cmd
    assert "rm -f .sync_tmp/airflow_pg.sql" in lenient_cmd


def test_include_parquet_includes_ml_parquet_and_llm_jsonl_on_pull_and_push(
    tmp_path: Path,
) -> None:
    # Pull command must match Spec §6.7 paths
    pull_cmd = _build_remote_pull_command(
        VastSyncConfig(host="root@1.2.3.4", include_parquet=True)
    )
    assert "data/processed/Abadon_data_preprocess_*/ml/*.parquet" in pull_cmd
    assert "data/processed/Abadon_data_preprocess_*/llm/*.jsonl" in pull_cmd

    # Push bundle must include ml/intent_train.parquet and llm/vietnamese_catalog.jsonl
    ver_dir = tmp_path / "data" / "processed" / "Abadon_data_preprocess_v1"
    (ver_dir / "ml").mkdir(parents=True)
    (ver_dir / "llm").mkdir(parents=True)
    (ver_dir / "lineage_manifest.json").write_text('{"v": 1}', encoding="utf-8")
    (ver_dir / "ml" / "intent_train.parquet").write_bytes(b"PARQUET_BYTES")
    (ver_dir / "llm" / "vietnamese_catalog.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    # Stray top-level parquet should not be swept when matching Spec §6.7
    (ver_dir / "stray.parquet").write_bytes(b"IGNORE_ME")

    captured: dict[str, object] = {}

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "ssh":
            captured["input"] = kwargs.get("input")
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    push_to_vast(
        VastSyncConfig(host="root@1.2.3.4", local_dir=tmp_path, include_parquet=True),
        run_cmd=_runner,
    )
    payload = captured["input"]
    assert isinstance(payload, bytes)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "data/processed/Abadon_data_preprocess_v1/ml/intent_train.parquet" in names
    assert "data/processed/Abadon_data_preprocess_v1/llm/vietnamese_catalog.jsonl" in names
    assert "data/processed/Abadon_data_preprocess_v1/stray.parquet" not in names


def test_vast_sync_reads_local_pg_creds_from_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    monkeypatch.delenv("POSTGRES_DB", raising=False)
    (tmp_path / ".env").write_text(
        "POSTGRES_USER=custom_user\r\nPOSTGRES_DB='custom_db'\r\n",
        encoding="utf-8",
    )
    recorded_cmds: list[list[str]] = []

    tar_bytes = _build_fake_remote_tar_bytes()

    def _runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        recorded_cmds.append(cmd)
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, stdout=tar_bytes, stderr=b"")
        if "pg_dump" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"-- dump", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    pull_from_vast(
        VastSyncConfig(host="root@1.2.3.4", local_dir=tmp_path, docker_restore=True),
        run_cmd=_runner,
    )
    pg_dump_cmd = next(c for c in recorded_cmds if "pg_dump" in c)
    psql_cmd = next(c for c in recorded_cmds if "psql" in c)
    assert "custom_user" in pg_dump_cmd and "custom_db" in pg_dump_cmd
    assert "custom_user" in psql_cmd and "custom_db" in psql_cmd
