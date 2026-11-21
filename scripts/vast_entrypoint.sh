#!/bin/bash
# vast.ai GPU instance entry point for Cart Abandonment ML training
# 
# Usage on vast.ai:
#   1. Provision instance with GPU (RTX 3090+ recommended for LLM, CPU-only for tabular)
#   2. Set this script as the on-start command
#   3. Environment variables needed:
#      - DATA_DIR: path to processed Parquet data
#      - OUTPUT_DIR: path to save model artifacts
#      - CHECKPOINT_DIR: path for checkpoint files (optional)
#      - MODELS: space-separated model names (optional, default: all)

set -euo pipefail

echo "=================================================="
echo " Cart Abandonment ML Training — vast.ai"
echo "=================================================="
echo " Instance: $(hostname)"
echo " GPU:      $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU-only')"
echo " RAM:      $(free -h | awk '/^Mem:/{print $2}')"
echo "=================================================="

# Defaults
REPO_DIR="${REPO_DIR:-/workspace/fine-tuning}"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/data/processed/ml}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/models}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
MODELS="${MODELS:-}"

# Clone repo if needed
if [ ! -d "${REPO_DIR}" ]; then
    echo "[Setup] Cloning repository..."
    git clone https://github.com/YOUR_REPO/fine-tuning.git "${REPO_DIR}"
fi

cd "${REPO_DIR}"

# Install dependencies
echo "[Setup] Installing Python dependencies..."
pip install -q -e ".[train]" 2>/dev/null || pip install -q lightgbm xgboost lifelines causalml scikit-learn pyarrow pydantic pyyaml

# Build training command
CMD="python scripts/train_all.py --data-dir ${DATA_DIR} --output-dir ${OUTPUT_DIR}"
if [ -n "${CHECKPOINT_DIR}" ]; then
    CMD="${CMD} --checkpoint-dir ${CHECKPOINT_DIR}"
fi
if [ -n "${MODELS}" ]; then
    CMD="${CMD} --models ${MODELS}"
fi

echo "[Training] Running: ${CMD}"
eval "${CMD}"

echo "[Done] Training complete!"
