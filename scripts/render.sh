#!/usr/bin/env bash
set -euo pipefail

# Activate the environment before running, for example:
# conda activate lpm

DATASET_PATH="${DATASET_PATH:-/path/to/dataset}"
OUTPUT_PATH="${OUTPUT_PATH:-./outputs/example}"
ITERATION="${ITERATION:-22000}"

python render.py \
  -s "${DATASET_PATH}" \
  -m "${OUTPUT_PATH}" \
  --iteration "${ITERATION}" \
  --skip_train
