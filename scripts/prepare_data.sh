#!/usr/bin/env bash
# Unzip WIDER_train.zip and WIDER_val.zip from ../datasets/widerface/raw/
# RetinaFace reads original/train/label.txt + images/ directly (no YOLO conversion needed!).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${ROOT}/../datasets/widerface"
RAW_DIR="${DATA_ROOT}/raw"
ORIG_DIR="${DATA_ROOT}/original"

mkdir -p "${ORIG_DIR}/train" "${ORIG_DIR}/val"

if [ ! -d "${ORIG_DIR}/train/images" ]; then
    echo ">>> Unzipping WIDER_train.zip ..."
    unzip -q "${RAW_DIR}/WIDER_train.zip" -d "${ORIG_DIR}"
    mv "${ORIG_DIR}/WIDER_train/images" "${ORIG_DIR}/train/images"
    rmdir "${ORIG_DIR}/WIDER_train"
fi

if [ ! -d "${ORIG_DIR}/val/images" ]; then
    echo ">>> Unzipping WIDER_val.zip ..."
    unzip -q "${RAW_DIR}/WIDER_val.zip" -d "${ORIG_DIR}"
    mv "${ORIG_DIR}/WIDER_val/images" "${ORIG_DIR}/val/images"
    rmdir "${ORIG_DIR}/WIDER_val"
fi

if [ ! -f "${ORIG_DIR}/train/label.txt" ]; then
    echo "[WARN] Missing ${ORIG_DIR}/train/label.txt!"
    echo "Download RetinaFace 5-landmark label.txt from README link and place it at:"
    echo "  ${ORIG_DIR}/train/label.txt"
    exit 1
fi

echo ">>> Dataset ready at ${ORIG_DIR}"
ls -ld "${ORIG_DIR}/train/images" "${ORIG_DIR}/val/images" "${ORIG_DIR}/train/label.txt"
