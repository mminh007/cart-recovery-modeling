"""Airflow DAG 1: Versioned Data Ingestion, Validation, Feature Engineering & Auto-Trigger.

Designed for Local Docker Compose (Phase 1) and zero-code-change migration to
Cloud Composer / AWS MWAA (Phase 2) via environment variables.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

_DEFAULT_REPO_ROOT = Path(os.getenv("REPO_ROOT", str(Path(__file__).resolve().parents[1])))
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))


def _get_repo_root() -> Path:
    return Path(os.getenv("REPO_ROOT", str(_DEFAULT_REPO_ROOT)))


def _get_data_root(repo_root: Path) -> Path:
    return Path(os.getenv("DATA_ROOT", str(repo_root / "data")))


def _resolve_data_dag_paths(context: dict[str, Any]) -> dict[str, str]:
    from src.utils.data_versioning import (
        derive_preprocess_version,
        extract_airflow_param,
        pull_task_xcom,
        resolve_raw_version,
    )

    xcom_data = pull_task_xcom(context, "ensure_raw_data")
    if xcom_data and "raw_dir" in xcom_data and "preprocess_dir" in xcom_data:
        return xcom_data

    repo_root = _get_repo_root()
    data_root = _get_data_root(repo_root)
    requested_raw = extract_airflow_param(
        context, "raw_version", env_key="RAW_VERSION", default="latest"
    )
    suffix = extract_airflow_param(
        context, "preprocess_suffix", env_key="PREPROCESS_SUFFIX", default=""
    )
    raw_version, raw_dir = resolve_raw_version(data_root, str(requested_raw))
    preprocess_version = derive_preprocess_version(raw_version, str(suffix or ""))
    preprocess_dir = data_root / "processed" / preprocess_version
    return {
        "raw_version": raw_version,
        "raw_dir": str(raw_dir),
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
    }


def task_ensure_raw_data(**context: Any) -> dict[str, Any]:
    """Ensure versioned raw data exists; bootstrap demo or auto-download from Kaggle if enabled."""
    from src.utils.data_versioning import (
        RAW_PREFIX,
        coerce_bool,
        derive_preprocess_version,
        extract_airflow_param,
        list_raw_versions,
        resolve_raw_version,
    )

    repo_root = _get_repo_root()
    data_root = _get_data_root(repo_root)
    use_demo = os.getenv("USE_SYNTHETIC_DEMO", "false").lower() == "true"
    auto_download = coerce_bool(
        extract_airflow_param(
            context,
            "auto_download_kaggle",
            env_key="AUTO_DOWNLOAD_KAGGLE",
            default=False,
        ),
        default=False,
    )

    requested_raw = extract_airflow_param(
        context, "raw_version", env_key="RAW_VERSION", default="latest"
    )
    suffix = extract_airflow_param(
        context, "preprocess_suffix", env_key="PREPROCESS_SUFFIX", default=""
    )
    req_str = str(requested_raw or "latest").strip() or "latest"
    downloaded = False

    if req_str.lower() == "latest" and not list_raw_versions(data_root):
        if use_demo:
            from scripts.download_datasets import generate_synthetic_demo_data

            raw_version = f"{RAW_PREFIX}0"
            raw_dir = data_root / "raw" / raw_version
            generated = generate_synthetic_demo_data(raw_dir)
            preprocess_version = derive_preprocess_version(raw_version, str(suffix or ""))
            preprocess_dir = data_root / "processed" / preprocess_version
            return {
                **{k: str(v) for k, v in generated.items()},
                "status": "synthetic_demo_generated",
                "raw_version": raw_version,
                "raw_dir": str(raw_dir),
                "preprocess_version": preprocess_version,
                "preprocess_dir": str(preprocess_dir),
            }
        if auto_download:
            from scripts.download_datasets import download_versioned_kaggle_datasets

            download_versioned_kaggle_datasets(data_root, raw_version="v1")
            req_str = "v1"
            downloaded = True
        else:
            # Raises descriptive FileNotFoundError
            resolve_raw_version(data_root, "latest")

    try:
        raw_version, raw_dir = resolve_raw_version(data_root, req_str)
    except FileNotFoundError:
        if not use_demo and auto_download and not downloaded:
            from scripts.download_datasets import download_versioned_kaggle_datasets

            download_versioned_kaggle_datasets(data_root, raw_version=req_str)
            downloaded = True
            raw_version, raw_dir = resolve_raw_version(data_root, req_str)
        else:
            raise

    preprocess_version = derive_preprocess_version(raw_version, str(suffix or ""))
    preprocess_dir = data_root / "processed" / preprocess_version

    rees_has_csv = (raw_dir / "rees46").exists() and any((raw_dir / "rees46").glob("*.csv"))
    if not rees_has_csv and use_demo:
        from scripts.download_datasets import generate_synthetic_demo_data

        generated = generate_synthetic_demo_data(raw_dir)
        return {
            **{k: str(v) for k, v in generated.items()},
            "status": "synthetic_demo_generated",
            "raw_version": raw_version,
            "raw_dir": str(raw_dir),
            "preprocess_version": preprocess_version,
            "preprocess_dir": str(preprocess_dir),
        }

    if not rees_has_csv and not use_demo and auto_download and not downloaded:
        from scripts.download_datasets import download_versioned_kaggle_datasets

        download_versioned_kaggle_datasets(data_root, raw_version=raw_version)
        downloaded = True
        rees_has_csv = (raw_dir / "rees46").exists() and any((raw_dir / "rees46").glob("*.csv"))

    if not rees_has_csv:
        raise FileNotFoundError(
            f"No raw CSVs found in {raw_dir / 'rees46'}. Populate {raw_dir}, "
            "enable auto_download_kaggle=True, or set USE_SYNTHETIC_DEMO=true for smoke testing."
        )

    return {
        "status": "kaggle_downloaded" if downloaded else "raw_files_present",
        "raw_version": raw_version,
        "raw_dir": str(raw_dir),
        "preprocess_version": preprocess_version,
        "preprocess_dir": str(preprocess_dir),
    }


def task_validate_raw_data(**context: Any) -> dict[str, Any]:
    """Run Stage 2 schema & null quality checks on the resolved raw version."""
    from src.data_prep.quality_filter import validate_raw_directory

    paths = _resolve_data_dag_paths(context)
    raw_dir = Path(paths["raw_dir"])
    preprocess_dir = Path(paths["preprocess_dir"])

    report = validate_raw_directory(raw_dir)
    report_path = preprocess_dir / "quality_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not report["overall_passed"]:
        raise ValueError(f"Raw data quality gate failed! See {report_path}")
    return {
        "overall_passed": True,
        "report_path": str(report_path),
        "raw_version": paths["raw_version"],
        "preprocess_version": paths["preprocess_version"],
    }


def task_run_feature_engineering(**context: Any) -> dict[str, Any]:
    """Run Stage 3 leakage-free feature engineering into the versioned preprocess folder."""
    from src.data_prep.feature_engineering import run_feature_pipeline
    from src.utils.data_versioning import extract_airflow_param, write_lineage_manifest

    repo_root = _get_repo_root()
    paths = _resolve_data_dag_paths(context)
    raw_dir = Path(paths["raw_dir"])
    preprocess_dir = Path(paths["preprocess_dir"])

    max_rows_env = os.getenv("MAX_REES46_ROWS", "").strip()
    max_rows = int(max_rows_env) if max_rows_env else None
    use_chunked = os.getenv("USE_CHUNKED_REES46", "false").lower() == "true"
    rees46_engine = str(
        extract_airflow_param(context, "rees46_engine", env_key="REES46_ENGINE", default="auto")
    )

    summary = run_feature_pipeline(
        raw_dir=raw_dir,
        ml_output_dir=preprocess_dir / "ml",
        llm_output_dir=preprocess_dir / "llm",
        schema_path=repo_root / "configs" / "feature_schema.yaml",
        max_rees46_rows=max_rows,
        use_chunked=use_chunked,
        rees46_engine=rees46_engine,
    )

    write_lineage_manifest(
        preprocess_dir,
        {
            "manifest_version": "1.0",
            "raw_version": paths["raw_version"],
            "preprocess_version": paths["preprocess_version"],
            "raw_dir": str(raw_dir),
            "preprocess_dir": str(preprocess_dir),
            "feature_schema_version": summary.get("schema_version"),
            "created_at": summary.get("completed_at"),
            "chunked_mode": summary.get("chunked_mode", False),
            "rees46_engine": summary.get("rees46_engine"),
            "use_synthetic_demo": os.getenv("USE_SYNTHETIC_DEMO", "false").lower() == "true",
            "tables": summary.get("tables", {}),
            "vietnamese_catalog_items": summary.get("vietnamese_catalog_items", 0),
        },
    )

    return {
        **summary,
        "raw_version": paths["raw_version"],
        "preprocess_version": paths["preprocess_version"],
        "preprocess_dir": str(preprocess_dir),
    }


def task_log_dataset_lineage_mlflow(**context: Any) -> dict[str, str]:
    """Record dataset version lineage in MLflow, update manifest, and sync Airflow Variables."""
    from src.utils.data_versioning import (
        coerce_bool,
        extract_airflow_param,
        read_lineage_manifest,
        sync_airflow_variables,
        write_lineage_manifest,
    )
    from src.utils.mlflow_config import (
        get_tracking_uri,
        initialize_experiments,
        log_run_to_mlflow,
    )

    repo_root = _get_repo_root()
    data_root = _get_data_root(repo_root)
    paths = _resolve_data_dag_paths(context)
    raw_version = paths["raw_version"]
    preprocess_version = paths["preprocess_version"]
    preprocess_dir = Path(paths["preprocess_dir"])

    exps = initialize_experiments()

    summary_path = preprocess_dir / "ml" / "feature_pipeline_summary.json"
    quality_path = preprocess_dir / "quality_report.json"
    manifest_path = preprocess_dir / "lineage_manifest.json"
    manifest = read_lineage_manifest(preprocess_dir)

    metrics: dict[str, float] = {}
    schema_version = str(manifest.get("feature_schema_version") or "")
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if not schema_version:
            schema_version = str(payload.get("schema_version") or "")
        for table_name, table_info in payload.get("tables", {}).items():
            safe_key = table_name.replace(".parquet", "").replace(".jsonl", "")
            row_count = table_info.get("rows", 0) if isinstance(table_info, dict) else table_info
            metrics[f"rows_{safe_key}"] = float(row_count)
        if "vietnamese_catalog_items" in payload:
            metrics["rows_vietnamese_catalog"] = float(payload["vietnamese_catalog_items"])

    artifacts = [p for p in (summary_path, quality_path, manifest_path) if p.exists()]
    mlflow_info = log_run_to_mlflow(
        experiment_key="intent_classifier",
        run_name=f"dataset-lineage-{preprocess_version}",
        params={
            "raw_version": raw_version,
            "preprocess_version": preprocess_version,
            "feature_schema_version": schema_version,
            "data_root": str(data_root),
            "use_synthetic_demo": os.getenv("USE_SYNTHETIC_DEMO", "false"),
        },
        metrics=metrics or {"experiments_initialized": float(len(exps))},
        artifact_paths=artifacts,
        tags={
            "pipeline": "data_prep",
            "stage": "lineage",
            "raw_version": raw_version,
            "preprocess_version": preprocess_version,
        },
    )

    tracking_uri = get_tracking_uri()
    manifest_updated = {
        **manifest,
        "raw_version": raw_version,
        "preprocess_version": preprocess_version,
        "data_mlflow_run_id": mlflow_info.get("run_id", ""),
        "mlflow_tracking_uri": tracking_uri,
    }
    write_lineage_manifest(preprocess_dir, manifest_updated)

    push_to_hf = coerce_bool(
        extract_airflow_param(
            context,
            "push_preprocessed_to_hf",
            env_key="PUSH_PREPROCESSED_TO_HF",
            default=False,
        ),
        default=False,
    )
    hf_dataset_publish_status = ""
    if push_to_hf:
        from src.utils.hf_hub import push_preprocessed_dataset_to_hf

        hf_push_res = push_preprocessed_dataset_to_hf(
            preprocess_dir=preprocess_dir,
            preprocess_version=preprocess_version,
        )
        hf_dataset_publish_status = str(hf_push_res.get("status", ""))
        manifest_updated = {
            **manifest_updated,
            "hf_dataset_publish": hf_push_res,
        }
        write_lineage_manifest(preprocess_dir, manifest_updated)

    sync_airflow_variables(
        data_root,
        init_auto_trigger_default=os.getenv("AUTO_TRIGGER_TRAINING", "true"),
    )

    result = {
        "tracking_uri": tracking_uri,
        "experiments_count": str(len(exps)),
        "raw_version": raw_version,
        "preprocess_version": preprocess_version,
        "data_mlflow_run_id": mlflow_info.get("run_id", ""),
    }
    if push_to_hf:
        result["hf_dataset_publish_status"] = hf_dataset_publish_status
    return result


def task_check_auto_trigger(**context: Any) -> bool:
    """Short-circuit gate checking run override Param or Airflow Variable AUTO_TRIGGER_TRAINING."""
    from src.utils.data_versioning import extract_airflow_param, should_auto_trigger_training

    override_val = extract_airflow_param(
        context,
        "auto_trigger_training",
        default="use_airflow_variable",
    )
    return should_auto_trigger_training(
        override_value=override_val,
        env_default=os.getenv("AUTO_TRIGGER_TRAINING", "true"),
    )


try:
    from airflow import DAG  # type: ignore[import-not-found]
    from airflow.models.param import Param  # type: ignore[import-not-found]
    from airflow.operators.python import (  # type: ignore[import-not-found]
        PythonOperator,
        ShortCircuitOperator,
    )
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator  # type: ignore[import-not-found]

    DEFAULT_ARGS = {
        "owner": "cart-abandon-mlops",
        "depends_on_past": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="cart_abandon_data_pipeline",
        default_args=DEFAULT_ARGS,
        description="Ingest versioned raw data, build versioned Parquet features, log MLflow lineage, and optionally trigger training",
        schedule=None,
        start_date=datetime(2026, 1, 1),
        catchup=False,
        params={
            "raw_version": Param(
                "latest",
                type="string",
                title="Raw Data Version",
                description="Raw snapshot folder under data/raw/ (e.g. 'latest', 'Abadon_data_raw_v0', or 'v0').",
            ),
            "preprocess_suffix": Param(
                "",
                type=["null", "string"],
                title="Preprocess Suffix (Optional)",
                description="Optional suffix (e.g. 'exp1' -> Abadon_data_preprocess_v0_exp1). Leave empty for standard 1:1 naming.",
            ),
            "auto_trigger_training": Param(
                "use_airflow_variable",
                enum=["use_airflow_variable", "true", "false"],
                title="Auto-Trigger ML Training DAG",
                description="Follow global Airflow Variable AUTO_TRIGGER_TRAINING, or force 'true'/'false' for this run.",
            ),
            "rees46_engine": Param(
                "auto",
                enum=["auto", "duckdb", "chunked", "memory"],
                title="REES46 Feature Engine",
                description="Engine for REES46 preprocessing ('auto' selects DuckDB when installed).",
            ),
            "auto_download_kaggle": Param(
                False,
                type="boolean",
                title="Auto-Download Kaggle Datasets",
                description="Automatically download missing raw datasets via Kaggle CLI when USE_SYNTHETIC_DEMO=false.",
            ),
            "push_preprocessed_to_hf": Param(
                False,
                type="boolean",
                title="Push Preprocessed Dataset to HuggingFace",
                description="Upload the versioned preprocessed dataset folder to HF_DATASET_REPO_ID after lineage logging.",
            ),
        },
        tags=["cart-abandonment", "data-pipeline", "versioned-lineage"],
    ) as dag:
        t_ingest = PythonOperator(
            task_id="ensure_raw_data",
            python_callable=task_ensure_raw_data,
        )
        t_validate = PythonOperator(
            task_id="validate_raw_data",
            python_callable=task_validate_raw_data,
        )
        t_features = PythonOperator(
            task_id="build_and_validate_features",
            python_callable=task_run_feature_engineering,
        )
        t_lineage = PythonOperator(
            task_id="log_mlflow_lineage",
            python_callable=task_log_dataset_lineage_mlflow,
        )
        t_check_trigger = ShortCircuitOperator(
            task_id="check_auto_trigger",
            python_callable=task_check_auto_trigger,
        )
        t_trigger_training = TriggerDagRunOperator(
            task_id="trigger_ml_training",
            trigger_dag_id="cart_abandon_ml_training",
            conf={
                "preprocess_version": "{{ ti.xcom_pull(task_ids='ensure_raw_data')['preprocess_version'] }}",
                "force_retrain": True,
            },
            wait_for_completion=False,
        )

        t_ingest >> t_validate >> t_features >> t_lineage >> t_check_trigger >> t_trigger_training
except ImportError:
    dag = None
