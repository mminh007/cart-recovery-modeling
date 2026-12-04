#!/bin/bash
# vast.ai GPU instance entry point for Cart Abandonment ML training
#
# Usage on vast.ai:
#   1. Provision instance with GPU (RTX 3090+ recommended for LLM, CPU-only for tabular)
#   2. Set this script as the on-start command
#   3. Environment variables:
#      - REPO_URL: Git repository URL to clone if REPO_DIR does not exist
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
REPO_URL="${REPO_URL:-}"
REPO_DIR="${REPO_DIR:-/workspace/fine-tuning}"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/data/processed/ml}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/models}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
MODELS="${MODELS:-}"

# Clone repo if needed
if [ ! -d "${REPO_DIR}" ]; then
    if [ -z "${REPO_URL}" ]; then
        echo "[Error] REPO_DIR (${REPO_DIR}) does not exist and REPO_URL is not set." >&2
        exit 1
    fi
    echo "[Setup] Cloning repository from ${REPO_URL}..."
    git clone "${REPO_URL}" "${REPO_DIR}"
fi

cd "${REPO_DIR}"

# Install dependencies matching pyproject.toml extras
echo "[Setup] Installing Python dependencies..."
pip install -q -e ".[ml,mlops]" 2>/dev/null || pip install -q lightgbm xgboost lifelines causalml scikit-learn pyarrow pydantic pyyaml

# Build training argument array safely (no eval)
ARGS=(
    --data-dir "${DATA_DIR}"
    --output-dir "${OUTPUT_DIR}"
)
if [ -n "${CHECKPOINT_DIR}" ]; then
    ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${MODELS}" ]; then
    read -r -a MODEL_ARRAY <<< "${MODELS}"
    ARGS+=(--models "${MODEL_ARRAY[@]}")
fi

echo "[Training] Running: python scripts/train_all.py ${ARGS[*]}"
python scripts/train_all.py "${ARGS[@]}"

echo "[Done] Training complete!"
