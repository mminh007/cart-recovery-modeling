#!/usr/bin/env python3
"""Train a single tabular ML model with checkpoint support.

Usage:
    python scripts/train_tabular.py --model intent_classifier --data-dir data/processed/ml --output-dir models
    python scripts/train_tabular.py --model churn_predictor --data-dir /content/drive/MyDrive/cart-abandonment/data/processed/ml --output-dir /content/drive/MyDrive/cart-abandonment/models
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single Cart Abandonment ML model")
    parser.add_argument("--model", type=str, required=True,
                       choices=["intent_classifier", "churn_predictor", "uplift_model", "timing_optimizer", "channel_selector"],
                       help="Model to train")
    parser.add_argument("--data-dir", type=Path, required=True, help="Processed Parquet directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Model artifact output directory")
    parser.add_argument("--schema-path", type=Path, default=Path("configs/feature_schema.yaml"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Checkpoint directory for resume support")
    args = parser.parse_args()

    from src.training.pipeline_runner import TrainingConfig, train_single_model
    from src.data_prep.chunked_io import PipelineStatus

    config = TrainingConfig(
        data_dir=args.data_dir,
        model_output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        schema_path=args.schema_path,
        models_to_train=[args.model],
    )

    pipeline_status = None
    if args.checkpoint_dir:
        status_path = args.checkpoint_dir / "pipeline_status.json"
        pipeline_status = PipelineStatus(status_path)

    start = time.time()
    result = train_single_model(args.model, config, pipeline_status)
    elapsed = time.time() - start

    print(f"\n{'='*60}")
    print(f"Model: {args.model}")
    print(f"Status: {result.get('status')}")
    print(f"Metrics: {result.get('metrics', {})}")
    print(f"Time: {elapsed:.1f}s")
    if result.get('artifact_path'):
        print(f"Artifact: {result['artifact_path']}")

    if result.get("status") != "completed":
        sys.exit(1)


if __name__ == "__main__":
    main()
