#!/bin/bash
# Stage 2: freeze the Stage-1 ViT and train the router on distance-selected attention maps.
# Usage: bash scripts/train_stage2.sh <dataset: cub|aircraft|scars> <stage1_checkpoint: .../checkpoints/model.pt> [backbone: dinov2|dinov1] [gpu_id]
set -eo pipefail

DATASET=${1:-cub}
STAGE1_CKPT=${2:?Path to the Stage-1 checkpoint (.../checkpoints/model.pt) is required}
BACKBONE=${3:-dinov2}
GPU_ID=${4:-0}

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG_DIR=${REPO_ROOT}/outputs/logs
mkdir -p "${LOG_DIR}"

CUDA_VISIBLE_DEVICES=${GPU_ID} python "${REPO_ROOT}/methods/contrastive_training/contrastive_training.py" \
    --stage 2 \
    --dataset_name "${DATASET}" \
    --backbone "${BACKBONE}" \
    --model_cfg "${REPO_ROOT}/configs/${DATASET}_stage2.yaml" \
    --warmup_model_dir "${STAGE1_CKPT}" \
    --use_best_model False \
    --epochs 30 \
    --batch_size 128 \
    --num_workers 8 \
    2>&1 | tee "${LOG_DIR}/${DATASET}_${BACKBONE}_stage2_$(date +%Y%m%d-%H%M%S).log"
