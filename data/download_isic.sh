#!/usr/bin/env bash
# Download ISIC 2018 Task 1 (lesion segmentation) train + val + test.
# ~10 GB total. Public, no registration required.
set -eo pipefail

cd "$(dirname "$0")"
mkdir -p isic && cd isic

BASE="https://isic-challenge-data.s3.amazonaws.com/2018"

download_and_extract() {
  local fname="$1"
  local out_dir="$2"
  if [ -d "$out_dir" ] && [ "$(ls -A "$out_dir" 2>/dev/null)" ]; then
    echo "[skip] $out_dir already populated"
    return
  fi
  if [ ! -f "$fname" ]; then
    echo "[download] $fname"
    curl -L --fail -o "$fname" "$BASE/$fname"
  fi
  echo "[extract] $fname -> $out_dir"
  mkdir -p "$out_dir"
  unzip -q -o "$fname" -d "$out_dir"
}

download_and_extract "ISIC2018_Task1-2_Training_Input.zip"     "train_images"
download_and_extract "ISIC2018_Task1_Training_GroundTruth.zip" "train_masks"
download_and_extract "ISIC2018_Task1-2_Validation_Input.zip"   "val_images"
download_and_extract "ISIC2018_Task1_Validation_GroundTruth.zip" "val_masks"
download_and_extract "ISIC2018_Task1-2_Test_Input.zip"         "test_images"
download_and_extract "ISIC2018_Task1_Test_GroundTruth.zip"     "test_masks"

echo "[done] ISIC 2018 ready under $(pwd)"
