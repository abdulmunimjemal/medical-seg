#!/usr/bin/env bash
# DRIVE retinal vessel segmentation dataset.
# Official source requires registration at https://drive.grand-challenge.org/
# Mirror commonly used for academic work: HuggingFace dataset hub.
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p drive && cd drive

if [ -d "training" ] && [ -d "test" ]; then
  echo "[skip] DRIVE already present"
  exit 0
fi

# HuggingFace mirror (public, no token needed)
HF_REPO="https://huggingface.co/datasets/MedSAM/DRIVE/resolve/main"

for split in training test; do
  if [ ! -f "${split}.zip" ]; then
    echo "[download] ${split}.zip"
    curl -L -o "${split}.zip" "$HF_REPO/${split}.zip" || {
      echo "[warn] HF mirror failed. Falling back to manual instructions:"
      echo "       1) Register at https://drive.grand-challenge.org/"
      echo "       2) Download training.zip + test.zip"
      echo "       3) Place them in $(pwd) and re-run."
      exit 1
    }
  fi
  echo "[extract] ${split}.zip"
  unzip -q -o "${split}.zip"
done

echo "[done] DRIVE ready under $(pwd)"
