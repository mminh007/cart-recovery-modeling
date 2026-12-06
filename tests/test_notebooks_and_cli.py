"""Verify all Jupyter notebooks (.ipynb) and CLI entrypoints work cleanly."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path


def test_all_notebooks_valid_json_and_python_syntax() -> None:
    nb_dir = Path("notebooks")
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert len(notebooks) >= 3

    for nb_path in notebooks:
        payload = json.loads(nb_path.read_text(encoding="utf-8"))
        assert payload.get("nbformat") == 4
        cells = payload.get("cells", [])
        assert len(cells) >= 5

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            raw_lines = cell.get("source", [])
            cleaned = "\n".join(
                line for line in ("".join(raw_lines)).splitlines()
                if not line.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned, filename=f"{nb_path.name}#cell-{idx}")


def test_cli_pipeline_entrypoints_subprocess(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    ml_dir = tmp_path / "processed" / "ml"
    llm_dir = tmp_path / "processed" / "llm"
    report_path = tmp_path / "processed" / "quality_report.json"

    subprocess.run(
        [sys.executable, "scripts/download_datasets.py", "--synthetic-demo", "--raw-dir", str(raw_dir)],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data_prep.quality_filter",
            "--data-root",
            str(raw_dir),
            "--report-path",
            str(report_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data_prep.feature_engineering",
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(ml_dir),
            "--llm-output-dir",
            str(llm_dir),
            "--schema-path",
            "configs/feature_schema.yaml",
        ],
        check=True,
    )

    assert report_path.exists()
    assert (ml_dir / "intent_train.parquet").exists()
    assert (ml_dir / "uplift_train.parquet").exists()
    assert (llm_dir / "vietnamese_catalog.jsonl").exists()


def test_colab_training_notebook_present_and_has_preprocessing_section() -> None:
    nb_dir = Path("notebooks")
    assert (nb_dir / "01_rees46_eda.ipynb").exists()
    assert (nb_dir / "02_hillstrom_criteo_eda.ipynb").exists()
    assert (nb_dir / "03_colab_training_pipeline.ipynb").exists()
    assert not (nb_dir / "colab_ml_training_template.ipynb").exists()

    nb = json.loads((nb_dir / "03_colab_training_pipeline.ipynb").read_text(encoding="utf-8"))
    source_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "run_training_pipeline" in source_text
    assert "use_chunked" in source_text or "process_rees46_chunked" in source_text
    assert "YOUR_REPO" not in source_text
    assert "uplift_train.parquet" in source_text

    nb01 = json.loads((nb_dir / "01_rees46_eda.ipynb").read_text(encoding="utf-8"))
    nb01_text = "\n".join("".join(c.get("source", [])) for c in nb01["cells"])
    assert "preprocess_rees46.py --raw-dir" not in nb01_text
    assert "preprocess_rees46.py --input-dir" in nb01_text


def test_vast_entrypoint_script_safe_and_matches_pyproject() -> None:
    script = Path("scripts/vast_entrypoint.sh").read_text(encoding="utf-8")
    assert "eval " not in script
    assert "YOUR_REPO" not in script
    assert '.[train]' not in script
    assert ".[ml" in script


def test_vast_and_chunked_cli_entrypoints_subprocess(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "chunked_ml"
    cp_dir = tmp_path / "checkpoints"

    subprocess.run(
        [sys.executable, "scripts/download_datasets.py", "--synthetic-demo", "--raw-dir", str(raw_dir)],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/preprocess_rees46.py",
            "--input-dir",
            str(raw_dir / "rees46"),
            "--output-dir",
            str(out_dir),
            "--checkpoint-dir",
            str(cp_dir),
            "--n-partitions",
            "2",
            "--n-workers",
            "2",
            "--chunk-size",
            "500",
            "--schema-path",
            "configs/feature_schema.yaml",
        ],
        check=True,
    )
    assert (out_dir / "intent_train.parquet").exists()
    assert (out_dir / "churn_train.parquet").exists()
    assert (out_dir / "timing_train.parquet").exists()
    assert (cp_dir / "pipeline_checkpoint.json").exists()

    for script in ("scripts/train_tabular.py", "scripts/train_all.py"):
        res = subprocess.run(
            [sys.executable, script, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "--data-dir" in res.stdout
        assert "--output-dir" in res.stdout

    llm_res = subprocess.run(
        [sys.executable, "scripts/run_llm_finetune.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--stage" in llm_res.stdout
    assert "--mode" in llm_res.stdout
