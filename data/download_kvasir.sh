#!/usr/bin/env bash
# Kvasir-SEG: polyp segmentation dataset. 1000 images + masks, ~46 MB.
# Public, no registration. https://datasets.simula.no/kvasir-seg/
set -eo pipefail

cd "$(dirname "$0")"
mkdir -p kvasir && cd kvasir

URL="https://datasets.simula.no/downloads/kvasir-seg.zip"
ZIP="kvasir-seg.zip"

if [ -d "Kvasir-SEG/images" ] && [ "$(ls -A Kvasir-SEG/images 2>/dev/null)" ]; then
  echo "[skip] Kvasir-SEG already extracted"
  exit 0
fi

if [ ! -f "$ZIP" ]; then
  echo "[download] $URL"
  curl -L --fail -o "$ZIP" "$URL"
fi

echo "[extract] $ZIP"
unzip -q -o "$ZIP"
echo "[done] Kvasir-SEG ready under $(pwd)"
ls -la Kvasir-SEG/ 2>/dev/null
