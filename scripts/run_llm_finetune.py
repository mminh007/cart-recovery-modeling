#!/usr/bin/env python3
"""CLI orchestrator for the independent Vietnamese LLM SFT & DPO Fine-Tuning pipeline.

Usage:
    # Local / Docker CPU smoke pipeline (end-to-end data + SFT + DPO + gates + MLflow):
    python scripts/run_llm_finetune.py --stage all --mode smoke

    # GPU / vast.ai full QLoRA training:
    python scripts/run_llm_finetune.py --stage all --mode qlora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vietnamese Cart Recovery LLM SFT/DPO Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "data", "sft", "dpo", "gates"],
        default="all",
        help="Pipeline stage to execute",
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "qlora"],
        default="smoke",
        help="'smoke' for CPU/Airflow validation or 'qlora' for GPU training",
    )
    parser.add_argument(
        "--catalog-jsonl",
        type=Path,
        default=Path("data/processed/llm/vietnamese_catalog.jsonl"),
    )
    parser.add_argument(
        "--output-data-dir",
        type=Path,
        default=Path("data/processed/llm"),
    )
    parser.add_argument(
        "--sft-config",
        type=Path,
        default=Path("configs/llm/sft_qwen2.5_7b.yaml"),
    )
    parser.add_argument(
        "--dpo-config",
        type=Path,
        default=Path("configs/llm/dpo_config.yaml"),
    )
    parser.add_argument("--max-combinations", type=int, default=128)
    args = parser.parse_args()

    from src.llm_finetune import (
        build_sft_and_dpo_datasets,
        check_llm_quality_gates,
        run_dpo_stage,
        run_sft_stage,
    )

    if args.stage in ("all", "data"):
        data_res = build_sft_and_dpo_datasets(
            catalog_jsonl=args.catalog_jsonl,
            output_dir=args.output_data_dir,
            max_combinations=args.max_combinations,
        )
        print(
            f"[LLM Data] SFT train={data_res['sft_train_rows']} | "
            f"eval={data_res['sft_eval_rows']} | DPO={data_res['dpo_rows']}"
        )

    if args.stage in ("all", "sft"):
        sft_res = run_sft_stage(sft_config_path=args.sft_config, mode=args.mode)
        print(f"[LLM SFT] {sft_res['status']} ({sft_res['mode']}) -> {sft_res['output_dir']}")
        print(f"  Metrics: {sft_res['metrics']}")

    if args.stage in ("all", "dpo"):
        metrics_out = args.output_data_dir / "llm_eval_metrics.json"
        dpo_res = run_dpo_stage(
            dpo_config_path=args.dpo_config,
            mode=args.mode,
            metrics_output_path=metrics_out,
        )
        print(f"[LLM DPO] {dpo_res['status']} ({dpo_res['mode']}) -> {dpo_res['output_dir']}")
        print(f"  Metrics: {dpo_res['metrics']}")

    if args.stage in ("all", "gates"):
        metrics_file = args.output_data_dir / "llm_eval_metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        try:
            gate_res = check_llm_quality_gates(metrics, raise_on_failure=True)
            print(f"[LLM Gates] ✅ ALL PASSED: {gate_res['gates']}")
        except RuntimeError as exc:
            print(f"[LLM Gates] ❌ {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
