#!/bin/bash
# SS-k-means evaluation of a checkpoint (reports 'SS-K-Means Train ACC Unlabelled_v2': All / Old / New).
# Usage: bash scripts/eval.sh <dataset: cub|aircraft|scars> <checkpoint: .../checkpoints/model.pt> <stage: 1|2> [backbone: dinov2|dinov1] [use_best_model: True|False] [gpu_id]
set -eo pipefail

DATASET=${1:-cub}
CKPT=${2:?Path to the checkpoint (.../checkpoints/model.pt) is required}
STAGE=${3:-2}
BACKBONE=${4:-dinov2}
USE_BEST_MODEL=${5:-False}
GPU_ID=${6:-0}

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)

CUDA_VISIBLE_DEVICES=${GPU_ID} python "${REPO_ROOT}/methods/clustering/evaluate.py" \
    --dataset_name "${DATASET}" \
    --backbone "${BACKBONE}" \
    --model_cfg "${REPO_ROOT}/configs/${DATASET}_stage${STAGE}.yaml" \
    --checkpoint "${CKPT}" \
    --use_best_model "${USE_BEST_MODEL}" \
    --batch_size 128 \
    --num_workers 8
