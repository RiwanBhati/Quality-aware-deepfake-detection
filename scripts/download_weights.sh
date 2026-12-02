#!/usr/bin/env bash
# Download the pretrained DeepfakeBench Xception checkpoint (84 MB) from Hugging Face.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS_DIR="${SCRIPT_DIR}/../weights"
mkdir -p "$WEIGHTS_DIR"

OUT_PATH="${WEIGHTS_DIR}/xception_best.pth"
URL="https://huggingface.co/ADPer/verity-weights/resolve/main/deepfakebench/xception_best.pth"

echo "[INFO] Downloading xception_best.pth to $OUT_PATH..."
curl -fL "$URL" -o "$OUT_PATH"
echo "[DONE] Saved $(du -h "$OUT_PATH" | cut -f1)"
