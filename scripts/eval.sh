#!/usr/bin/env bash
set -euo pipefail

# Activate the environment before running, for example:
# conda activate lpm

OUTPUT_PATH="${OUTPUT_PATH:-./outputs/example}"

python metrics.py -m "${OUTPUT_PATH}"
