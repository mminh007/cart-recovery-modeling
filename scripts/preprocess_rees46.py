#!/usr/bin/env python3
"""Chunked REES46 preprocessing CLI with checkpoint/resume support.

Usage:
    python scripts/preprocess_rees46.py --input-dir data/raw/rees46 --output-dir data/processed/ml
    python scripts/preprocess_rees46.py --input-dir data/raw/rees46 --output-dir data/processed/ml --checkpoint-dir /content/drive/MyDrive/cart-abandonment/checkpoints
    python scripts/preprocess_rees46.py --input-dir data/raw/rees46 --output-dir data/processed/ml --n-partitions 8 --n-workers 4 --chunk-size 1000000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunked REES46 Preprocessing with Checkpoint/Resume"
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Path to REES46 CSV directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Parquet files")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Checkpoint directory (use Drive path for Colab)")
    parser.add_argument("--n-partitions", type=int, default=4, help="Number of user partitions (default: 4)")
    parser.add_argument("--n-workers", type=int, default=1, help="Parallel partition workers (default: 1)")
    parser.add_argument("--chunk-size", type=int, default=2_000_000, help="Rows per CSV chunk (default: 2M)")
    parser.add_argument("--max-rows", type=int, default=None, help="Max rows per CSV file (for testing)")
    parser.add_argument("--schema-path", type=Path, default=None, help="Optional feature_schema.yaml for validation")
    args = parser.parse_args()

    from src.data_prep.rees46_processor import process_rees46_chunked

    print("REES46 Chunked Preprocessing")
    print(f"  Input:       {args.input_dir}")
    print(f"  Output:      {args.output_dir}")
    print(f"  Checkpoint:  {args.checkpoint_dir or 'disabled'}")
    print(f"  Partitions:  {args.n_partitions}")
    print(f"  Workers:     {args.n_workers}")
    print(f"  Chunk size:  {args.chunk_size:,}")

    start = time.time()
    output_paths = process_rees46_chunked(
        rees46_dir=args.input_dir,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        n_partitions=args.n_partitions,
        n_workers=args.n_workers,
        checkpoint_dir=args.checkpoint_dir,
        max_rows_per_file=args.max_rows,
        schema_path=args.schema_path,
    )

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")
    for name, path in output_paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
