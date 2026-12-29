#!/usr/bin/env bash
# Batch ablation queue for Platform A (pure PyTorch RetinaFace).
# Every experiment locks Neck(fpn_ssh, 64ch), Head, Loss, Data, Seed and swaps ONE variable at a time!
#
# Usage:
#   # Quick 1-epoch smoke test of the first 2 models:
#   EPOCHS=1 GROUP=smoke bash scripts/run_ablations.sh
#
#   # Run Group 1 (Backbone conv-block ablations, ~6 models):
#   EPOCHS=100 GROUP=backbone bash scripts/run_ablations.sh
#
#   # Run Group 2 (Neck + Activation + Loss ablations):
#   EPOCHS=100 GROUP=neck_act bash scripts/run_ablations.sh
set -euo pipefail

GROUP="${GROUP:-smoke}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ "${GROUP}" = "smoke" ]; then
    bash "${ROOT}/scripts/run_exp.sh" A1_dsconv "--backbone mobilenet025 --neck fpn_ssh --act relu" "Baseline: DSConv (MobileNet0.25)"
    bash "${ROOT}/scripts/run_exp.sh" A6_repvgg "--backbone repvgg --neck fpn_ssh --act relu"       "Backbone: RepVGG (fused 3x3)"
    exit 0
fi

if [ "${GROUP}" = "backbone" ] || [ "${GROUP}" = "all" ]; then
    bash "${ROOT}/scripts/run_exp.sh" A1_dsconv       "--backbone mobilenet025 --neck fpn_ssh --act relu" "Baseline: DSConv (MobileNet0.25)"
    bash "${ROOT}/scripts/run_exp.sh" A2_shufflev2    "--backbone shufflev2 --neck fpn_ssh --act relu"    "Backbone: ShuffleNetV2"
    bash "${ROOT}/scripts/run_exp.sh" A3_csp_c3       "--backbone csp_c3 --neck fpn_ssh --act relu"       "Backbone: CSP-C3"
    bash "${ROOT}/scripts/run_exp.sh" A4_mbconv       "--backbone mbconv --neck fpn_ssh --act relu"       "Backbone: MBConv (+SE)"
    bash "${ROOT}/scripts/run_exp.sh" A5_fused_mbconv "--backbone fused_mbconv --neck fpn_ssh --act relu" "Backbone: Shallow Fused-MBConv"
    bash "${ROOT}/scripts/run_exp.sh" A6_repvgg       "--backbone repvgg --neck fpn_ssh --act relu"       "Backbone: RepVGG (fused 3x3)"
    bash "${ROOT}/scripts/run_exp.sh" A7_convnext     "--backbone convnext --neck fpn_ssh --act relu"     "Backbone: ConvNeXt-BN 7x7 DW"
fi

if [ "${GROUP}" = "neck_act" ] || [ "${GROUP}" = "all" ]; then
    # Use csp_c3 (or your winning backbone) to ablate Neck, Attention, Activation, Landmark Loss
    BASE_BB="${BASE_BB:-csp_c3}"
    bash "${ROOT}/scripts/run_exp.sh" A8_neck_c2f  "--backbone ${BASE_BB} --neck fpn_c2f --act relu"                    "Neck: SSH -> C2f"
    bash "${ROOT}/scripts/run_exp.sh" A9_neck_ca   "--backbone ${BASE_BB} --neck fpn_ssh_ca --act relu"                 "Neck: SSH + CA attention"
    bash "${ROOT}/scripts/run_exp.sh" A10_act_silu "--backbone ${BASE_BB} --neck fpn_ssh --act silu"                    "Act: ReLU -> SiLU"
    bash "${ROOT}/scripts/run_exp.sh" A11_wingloss "--backbone ${BASE_BB} --neck fpn_ssh --act relu --landm-loss wing"  "Landmark Loss: SmoothL1 -> Wing"
fi
