#!/usr/bin/env bash
set -euo pipefail

# Activate the environment before running, for example:
# conda activate lpm

DATASET_PATH="${DATASET_PATH:-/path/to/dataset}"
OUTPUT_PATH="${OUTPUT_PATH:-./outputs/example}"
IMAGES_DIR="${IMAGES_DIR:-images}"
ITERATIONS="${ITERATIONS:-22000}"
PORT="${PORT:-6009}"

python -u train.py \
  -s "${DATASET_PATH}" \
  -i "${IMAGES_DIR}" \
  --eval \
  -m "${OUTPUT_PATH}" \
  --iterations "${ITERATIONS}" \
  --test_iterations 7000 "${ITERATIONS}" \
  --save_iterations "${ITERATIONS}" \
  --densify_from_iter 500 \
  --densify_until_iter 15000 \
  --reset_from_iter 500 \
  --reset_until_iter 15000 \
  --densification_interval 100 \
  --reset_interval 100 \
  --angle 45 \
  --Grouping \
  --grouping_method Opacity-weighted \
  --UTR_main 0.8 \
  --UTR_late 0.7 \
  --grouping_from_iter 16000 \
  --grouping_late_from_iter 16000 \
  --grouping_until_iter "${ITERATIONS}" \
  --grouping_interval_main 500 \
  --grouping_interval_late 250 \
  --regularization_mode dropout \
  --dropout_rate 0.06 \
  --dropout_opacity 0.02 \
  --significance_pruning \
  --significance_from_iter 9000 \
  --significance_until_iter 12000 \
  --significance_interval 250 \
  --port "${PORT}"
