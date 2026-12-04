#!/usr/bin/env python3
"""Orchestrate training of all 5 Cart Abandonment ML models.

Usage:
    python scripts/train_all.py --data-dir data/processed/ml --output-dir models
    python scripts/train_all.py --data-dir /path/to/data --output-dir /path/to/models --checkpoint-dir /path/to/checkpoints
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all Cart Abandonment ML models")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--schema-path", type=Path, default=Path("configs/feature_schema.yaml"))
    parser.add_argument("--models", nargs="+", default=None,
                       help="Specific models to train (default: all 5)")
    args = parser.parse_args()

    from src.training.pipeline_runner import TrainingConfig, run_training_pipeline

    models = args.models or [
        "intent_classifier", "churn_predictor", "uplift_model",
        "timing_optimizer", "channel_selector",
    ]

    config = TrainingConfig(
        data_dir=args.data_dir,
        model_output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        schema_path=args.schema_path,
        models_to_train=models,
    )

    results = run_training_pipeline(config)
    
    print(f"\n{'='*60}")
    print("TRAINING PIPELINE SUMMARY")
    print(f"{'='*60}")
    for model_name, info in results["models"].items():
        emoji = "✅" if info.get("status") == "completed" else "❌"
        print(f"  {emoji} {model_name}: {info.get('status')} | {info.get('metrics', {})}")

    any_failed = any(info.get("status") != "completed" for info in results["models"].values())
    gate_info = results.get("quality_gates")
    blocking_failed = bool(gate_info and not gate_info.get("all_blocking_passed", True))
    if any_failed or blocking_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
