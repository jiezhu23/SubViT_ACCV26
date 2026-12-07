#!/bin/bash
# Stage 1: fine-tune the ViT on ATS token sequences (subdivided patches from a randomly sampled attention head).
# Usage: bash scripts/train_stage1.sh <dataset: cub|aircraft|scars> [backbone: dinov2|dinov1] [gpu_id]
set -eo pipefail

DATASET=${1:-cub}
BACKBONE=${2:-dinov2}
GPU_ID=${3:-0}

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG_DIR=${REPO_ROOT}/outputs/logs
mkdir -p "${LOG_DIR}"

CUDA_VISIBLE_DEVICES=${GPU_ID} python "${REPO_ROOT}/methods/contrastive_training/contrastive_training.py" \
    --stage 1 \
    --dataset_name "${DATASET}" \
    --backbone "${BACKBONE}" \
    --model_cfg "${REPO_ROOT}/configs/${DATASET}_stage1.yaml" \
    --epochs 200 \
    --batch_size 128 \
    --num_workers 8 \
    --train_report_interval 20 \
    2>&1 | tee "${LOG_DIR}/${DATASET}_${BACKBONE}_stage1_$(date +%Y%m%d-%H%M%S).log"
