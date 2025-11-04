#!/usr/bin/env bash
set -e
# Script to download model weights for BeautyGAN and GFPGAN (CPU mode).
# Place weights in backend/models/.
MODELS_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Models dir: $MODELS_DIR"

# BeautyGAN weights: the URL below is a placeholder.
# Replace with a valid checkpoint URL for the specific BeautyGAN implementation you prefer.
BEAUTYGAN_URL="https://huggingface.co/beautygan/beautygan-original/resolve/main/beautygan.pth"
BEAUTYGAN_PATH="$MODELS_DIR/beautygan.pth"

if [ -f "$BEAUTYGAN_PATH" ]; then
  echo "BeautyGAN weights already present."
else
  echo "Downloading BeautyGAN weights..."
  if command -v curl >/dev/null 2>&1; then
    curl -L -o "$BEAUTYGAN_PATH" "$BEAUTYGAN_URL" || { echo "Download failed: please provide BeautyGAN weights manually."; rm -f "$BEAUTYGAN_PATH"; exit 1; }
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$BEAUTYGAN_PATH" "$BEAUTYGAN_URL" || { echo "Download failed: please provide BeautyGAN weights manually."; rm -f "$BEAUTYGAN_PATH"; exit 1; }
  else
    echo "Neither curl nor wget available; please download BeautyGAN weights manually to $BEAUTYGAN_PATH"
    exit 1
  fi
  echo "BeautyGAN weights downloaded to $BEAUTYGAN_PATH"
fi

echo "GFPGAN: the gfpgan package usually downloads its weights automatically on first run."
echo "If GFPGAN needs manual weights, follow: https://github.com/TencentARC/GFPGAN"

echo "Done. Note: if the BEAUTYGAN_URL is invalid, replace BEAUTYGAN_URL in this script with the correct link to a checkpoint."