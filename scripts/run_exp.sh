#!/usr/bin/env bash
# Unified single-experiment pipeline:
#   Train -> WIDER FACE Eval (Easy/Medium/Hard) -> Export ONNX (RepVGG auto-fuse) -> Benchmark -> Compare Table
#
# Usage:
#   bash scripts/run_exp.sh <exp_name> "<extra_train_args>" "<note>"
# Example:
#   EPOCHS=100 BATCH=32 bash scripts/run_exp.sh A6_repvgg "--backbone repvgg --neck fpn_ssh --act relu" "RepVGG backbone"
set -euo pipefail

if [ $# -lt 2 ]; then
    echo 'Usage: bash scripts/run_exp.sh <exp_name> "<train_args>" [note]'
    exit 1
fi

NAME="$1"
EXTRA_ARGS="$2"
NOTE="${3:-${EXTRA_ARGS}}"

EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-32}"
IMG_SIZE="${IMG_SIZE:-640}"
LR="${LR:-0.01}"
WORKERS="${WORKERS:-8}"
TRAIN_LABEL="${TRAIN_LABEL:-../datasets/widerface/original/train/label.txt}"
VAL_IMAGES="${VAL_IMAGES:-../datasets/widerface/original/val/images}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
EXP_DIR="${ROOT}/runs/${NAME}"
BEST="${EXP_DIR}/weights/best.pt"
METRICS="${EXP_DIR}/metrics.json"
TXT_DIR="${ROOT}/widerface_evaluate/widerface_txt_${NAME}"

echo "==================== [1/4] Training ${NAME} ===================="
# shellcheck disable=SC2086
python3 "${ROOT}/train.py" \
    --train-label "${TRAIN_LABEL}" \
    --img-size "${IMG_SIZE}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH}" \
    --lr "${LR}" \
    --workers "${WORKERS}" \
    --name "${NAME}" \
    ${EXTRA_ARGS}

echo "==================== [2/4] WIDER FACE Eval ${NAME} ===================="
rm -rf "${TXT_DIR}"
python3 "${ROOT}/eval_widerface.py" \
    --weights "${BEST}" \
    --val-images "${VAL_IMAGES}" \
    --save-folder "${TXT_DIR}" \
    --img-size "${IMG_SIZE}" \
    --save-json "${METRICS}"

echo "==================== [3/4] Export ONNX & Benchmark ${NAME} ===================="
python3 "${ROOT}/export_onnx.py" \
    --weights "${BEST}" \
    --img-size "${IMG_SIZE}" \
    --simplify \
    --name "${NAME}" \
    --note "${NOTE}" \
    --save-json "${METRICS}"

echo "==================== [4/4] Side-by-Side Comparison ===================="
python3 "${ROOT}/scripts/compare.py"
