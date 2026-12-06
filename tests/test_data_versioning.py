"""Unit tests for versioned dataset resolution, lineage manifests, and Airflow UI toggles."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.utils.data_versioning import (
    AUTO_TRIGGER_VAR_KEY,
    AVAILABLE_VERSIONS_VAR_KEY,
    coerce_bool,
    derive_preprocess_version,
    extract_airflow_param,
    list_preprocess_versions,
    list_raw_versions,
    read_lineage_manifest,
    resolve_preprocess_version,
    resolve_raw_version,
    should_auto_trigger_training,
    sync_airflow_variables,
    write_lineage_manifest,
)


class _FakeVariableStore:
    store: dict[str, str] = {}

    @classmethod
    def get(cls, key: str, default_var: object = None) -> object:
        return cls.store.get(key, default_var)

    @classmethod
    def set(cls, key: str, value: str, description: str | None = None) -> None:
        cls.store[key] = value


def test_numeric_sorting_and_shorthand_resolution(tmp_path: Path) -> None:
    for n in (0, 2, 10):
        (tmp_path / "raw" / f"Abadon_data_raw_v{n}" / "rees46").mkdir(parents=True)
    assert list_raw_versions(tmp_path) == [
        "Abadon_data_raw_v0",
        "Abadon_data_raw_v2",
        "Abadon_data_raw_v10",
    ]
    ver, path = resolve_raw_version(tmp_path, "latest")
    assert ver == "Abadon_data_raw_v10"
    assert path == tmp_path / "raw" / "Abadon_data_raw_v10"
    assert resolve_raw_version(tmp_path, "v2")[0] == "Abadon_data_raw_v2"


def test_preprocess_resolution_ignores_empty_stubs_and_breaks_ties_by_timestamp(
    tmp_path: Path,
) -> None:
    v1_dir = tmp_path / "processed" / "Abadon_data_preprocess_v1"
    (v1_dir / "ml").mkdir(parents=True)
    write_lineage_manifest(
        v1_dir,
        {"created_at": "2026-12-06T08:00:00+00:00", "raw_version": "Abadon_data_raw_v1"},
    )

    v1_exp = tmp_path / "processed" / "Abadon_data_preprocess_v1_exp1"
    (v1_exp / "ml").mkdir(parents=True)
    write_lineage_manifest(
        v1_exp,
        {"created_at": "2026-12-06T09:00:00+00:00", "raw_version": "Abadon_data_raw_v1"},
    )

    # Empty stub without ml/ or lineage_manifest.json must be ignored
    (tmp_path / "processed" / "Abadon_data_preprocess_v2").mkdir(parents=True)

    versions = list_preprocess_versions(tmp_path)
    assert versions == ["Abadon_data_preprocess_v1", "Abadon_data_preprocess_v1_exp1"]
    assert resolve_preprocess_version(tmp_path, "latest")[0] == "Abadon_data_preprocess_v1_exp1"
    assert resolve_preprocess_version(tmp_path, "v1")[0] == "Abadon_data_preprocess_v1"


def test_manifestless_newer_preprocess_dir_beats_older_manifest_dir(
    tmp_path: Path,
) -> None:
    v1_dir = tmp_path / "processed" / "Abadon_data_preprocess_v1"
    (v1_dir / "ml").mkdir(parents=True)
    write_lineage_manifest(
        v1_dir,
        {"created_at": "2026-12-05T08:00:00Z", "raw_version": "Abadon_data_raw_v1"},
    )
    os.utime(v1_dir, (1_700_000_000.0, 1_700_000_000.0))

    v1_exp = tmp_path / "processed" / "Abadon_data_preprocess_v1_exp1"
    (v1_exp / "ml").mkdir(parents=True)
    os.utime(v1_exp, (1_800_000_000.0, 1_800_000_000.0))

    assert list_preprocess_versions(tmp_path) == [
        "Abadon_data_preprocess_v1",
        "Abadon_data_preprocess_v1_exp1",
    ]
    assert resolve_preprocess_version(tmp_path, "latest")[0] == "Abadon_data_preprocess_v1_exp1"


def test_traversal_and_malformed_inputs_raise_value_error(tmp_path: Path) -> None:
    for bad in ("../secret", "foo/bar", "Abadon_data_raw_v-1", "random_folder"):
        with pytest.raises(ValueError):
            resolve_raw_version(tmp_path, bad)
        with pytest.raises(ValueError):
            resolve_preprocess_version(tmp_path, bad)
    with pytest.raises(ValueError):
        derive_preprocess_version("Abadon_data_raw_v0", suffix="../bad")
    assert (
        derive_preprocess_version("Abadon_data_raw_v3", suffix="exp_a")
        == "Abadon_data_preprocess_v3_exp_a"
    )


def test_missing_deleted_version_lists_available_versions(tmp_path: Path) -> None:
    (tmp_path / "processed" / "Abadon_data_preprocess_v1" / "ml").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Abadon_data_preprocess_v1"):
        resolve_preprocess_version(tmp_path, "Abadon_data_preprocess_v0")


def test_variable_sync_preserves_user_false_toggle_and_coerces_bools(
    tmp_path: Path,
) -> None:
    _FakeVariableStore.store.clear()
    (tmp_path / "processed" / "Abadon_data_preprocess_v0" / "ml").mkdir(parents=True)

    synced = sync_airflow_variables(
        tmp_path,
        init_auto_trigger_default="true",
        variable_cls=_FakeVariableStore,
    )
    assert synced == ["Abadon_data_preprocess_v0"]
    assert _FakeVariableStore.store[AUTO_TRIGGER_VAR_KEY] == "true"
    assert json.loads(_FakeVariableStore.store[AVAILABLE_VERSIONS_VAR_KEY]) == [
        "Abadon_data_preprocess_v0"
    ]

    # Simulate user switching OFF on Airflow UI; subsequent sync must NOT overwrite it
    _FakeVariableStore.store[AUTO_TRIGGER_VAR_KEY] = "false"
    sync_airflow_variables(
        tmp_path,
        init_auto_trigger_default="true",
        variable_cls=_FakeVariableStore,
    )
    assert _FakeVariableStore.store[AUTO_TRIGGER_VAR_KEY] == "false"

    assert (
        should_auto_trigger_training("use_airflow_variable", variable_cls=_FakeVariableStore)
        is False
    )
    assert should_auto_trigger_training("true", variable_cls=_FakeVariableStore) is True
    assert should_auto_trigger_training("false", variable_cls=_FakeVariableStore) is False

    assert coerce_bool("true") is True
    assert coerce_bool("false") is False
    assert coerce_bool(True) is True
    assert coerce_bool(False) is False

    ctx = {
        "dag_run": type("DR", (), {"conf": {"force_retrain": "true", "preprocess_version": ""}})(),
        "params": {"preprocess_version": "v0"},
    }
    assert extract_airflow_param(ctx, "preprocess_version", default="latest") == "v0"
    assert coerce_bool(extract_airflow_param(ctx, "force_retrain", default=False)) is True
    assert read_lineage_manifest(tmp_path / "nonexistent") == {}
