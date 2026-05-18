#!/usr/bin/env bash
# Run both models' eval on Kvasir test split and produce a comparison table.
set -eo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH=.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

UNET_CKPT=${UNET_CKPT:-checkpoints/unet_kvasir_best.pt}
SAM2_CKPT=${SAM2_CKPT:-checkpoints/sam2_kvasir_best.pt}

if [ ! -f "$UNET_CKPT" ]; then
  echo "[warn] U-Net checkpoint missing: $UNET_CKPT"; exit 1
fi
if [ ! -f "$SAM2_CKPT" ]; then
  echo "[warn] SAM 2 checkpoint missing: $SAM2_CKPT"; exit 1
fi

echo "[1/3] Evaluating U-Net on Kvasir test"
.venv/bin/python -m src.eval.metrics --checkpoint "$UNET_CKPT" --dataset kvasir --split test

echo "[2/3] Evaluating SAM 2 + LoRA on Kvasir test"
.venv/bin/python -m src.eval.metrics --checkpoint "$SAM2_CKPT" --dataset kvasir --split test

echo "[3/3] Building comparison table"
.venv/bin/python scripts/build_results_table.py \
  outputs/unet_kvasir_best_kvasir_test.json \
  outputs/sam2_kvasir_best_kvasir_test.json
