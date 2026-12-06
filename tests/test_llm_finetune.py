"""Unit & CLI tests for the independent Vietnamese LLM SFT & DPO fine-tuning pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.download_datasets import generate_synthetic_demo_data
from src.data_prep.catalog_loader import export_catalog_jsonl
from src.llm_finetune import (
    build_sft_and_dpo_datasets,
    check_llm_quality_gates,
    evaluate_sft_guardrails,
)
from src.utils.prompt_templates import CHANNEL_CHAR_LIMITS


def test_build_sft_and_dpo_datasets_and_guardrail_compliance(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    llm_dir = tmp_path / "processed" / "llm"
    generate_synthetic_demo_data(raw_dir, seed=12, n_users=20)
    catalog_jsonl = llm_dir / "vietnamese_catalog.jsonl"
    export_catalog_jsonl(raw_dir / "tiki_shopee_catalog", catalog_jsonl)

    summary = build_sft_and_dpo_datasets(
        catalog_jsonl=catalog_jsonl,
        output_dir=llm_dir,
        max_combinations=64,
        seed=42,
    )
    assert summary["sft_train_rows"] > 0
    assert summary["sft_eval_rows"] > 0
    assert summary["dpo_rows"] > 0

    sft_eval_path = Path(summary["sft_eval_file"])
    dpo_path = Path(summary["dpo_file"])
    assert sft_eval_path.exists()
    assert dpo_path.exists()

    sft_eval = [json.loads(line) for line in sft_eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in sft_eval:
        ch = rec["metadata"]["channel"]
        reply = rec["messages"][-1]["content"]
        assert len(reply) <= CHANNEL_CHAR_LIMITS[ch]

    metrics = evaluate_sft_guardrails(sft_eval)
    assert metrics["hallucination_rate"] == 0.0
    assert metrics["tone_compliance"] == 1.0
    assert metrics["char_limit_compliance"] == 1.0
    assert check_llm_quality_gates(metrics, raise_on_failure=True)["all_passed"] is True

    # Rejected DPO samples must intentionally violate guardrails so DPO learns the boundary
    dpo_rows = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rejected_as_sft = [
        {
            "messages": [{"role": "assistant", "content": r["rejected"]}],
            "metadata": r["metadata"],
        }
        for r in dpo_rows
    ]
    rej_metrics = evaluate_sft_guardrails(rejected_as_sft)
    assert (
        rej_metrics["hallucination_rate"] > 0.0
        or rej_metrics["tone_compliance"] < 1.0
        or rej_metrics["char_limit_compliance"] < 1.0
    )


def test_llm_quality_gates_catch_hallucinations_and_spam() -> None:
    bad_records = [
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "MUA NGAY!!! Giảm sốc 50% + FREESHIP cho Áo Thun Coolmate chỉ hôm nay!",
                }
            ],
            "metadata": {
                "product_name": "Áo Thun Nam Cotton Co Giãn 4 Chiều Coolmate",
                "short_name": "Áo Thun Nam Cotton",
                "price_vnd": 159000,
                "allowed_discount_pct": 0,
                "channel": "zalo",
            },
        }
    ]
    metrics = evaluate_sft_guardrails(bad_records)
    assert metrics["hallucination_rate"] > 0.0
    assert metrics["tone_compliance"] < 1.0

    with pytest.raises(RuntimeError, match="LLM Quality Gate"):
        check_llm_quality_gates(metrics, raise_on_failure=True)


def test_run_llm_finetune_cli_smoke_mode_logs_to_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    llm_dir = tmp_path / "processed" / "llm"
    sft_out = tmp_path / "models" / "sft"
    dpo_out = tmp_path / "models" / "dpo"
    mlruns_dir = tmp_path / "mlruns"

    generate_synthetic_demo_data(raw_dir, seed=5, n_users=15)
    catalog_jsonl = llm_dir / "vietnamese_catalog.jsonl"
    export_catalog_jsonl(raw_dir / "tiki_shopee_catalog", catalog_jsonl)

    sft_cfg = tmp_path / "sft.yaml"
    sft_cfg.write_text(
        f'base_model: "Qwen/Qwen2.5-7B-Instruct"\n'
        f'experiment_name: "cart-abandon/llm/sft-finetune"\n'
        f'train_file: "{(llm_dir / "sft_train.jsonl").as_posix()}"\n'
        f'eval_file: "{(llm_dir / "sft_eval.jsonl").as_posix()}"\n'
        f'output_dir: "{sft_out.as_posix()}"\n'
        f"max_seq_length: 2048\n",
        encoding="utf-8",
    )
    dpo_cfg = tmp_path / "dpo.yaml"
    dpo_cfg.write_text(
        f'sft_adapter_path: "{sft_out.as_posix()}"\n'
        f'experiment_name: "cart-abandon/llm/dpo-alignment"\n'
        f'dpo_file: "{(llm_dir / "dpo_pairs.jsonl").as_posix()}"\n'
        f'output_dir: "{dpo_out.as_posix()}"\n'
        f"beta: 0.1\n",
        encoding="utf-8",
    )

    env = dict(**__import__("os").environ)
    env["MLFLOW_LOCAL_DIR"] = str(mlruns_dir)
    env["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:59999"

    subprocess.run(
        [
            sys.executable,
            "scripts/run_llm_finetune.py",
            "--stage",
            "all",
            "--mode",
            "smoke",
            "--catalog-jsonl",
            str(catalog_jsonl),
            "--output-data-dir",
            str(llm_dir),
            "--sft-config",
            str(sft_cfg),
            "--dpo-config",
            str(dpo_cfg),
        ],
        check=True,
        env=env,
    )

    assert (sft_out / "adapter_config_manifest.json").exists()
    assert (dpo_out / "dpo_adapter_manifest.json").exists()
    assert (llm_dir / "llm_eval_metrics.json").exists()
    assert any((mlruns_dir / "runs").glob("llm_sft_*.json"))
    assert any((mlruns_dir / "runs").glob("llm_dpo_*.json"))
