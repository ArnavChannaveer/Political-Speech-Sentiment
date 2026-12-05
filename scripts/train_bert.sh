#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# FITTING: owner launches this script manually. Existing runs are preserved.
# Keep the data, LR, seed, speech batch, token budget and stopping rules comparable.
exec .venv/bin/speeches train-transformer \
  --data data/processed/congress114 --output models/bert-base-c114 \
  --base-model pretrained/bert-base-uncased \
  --epochs 10 --batch-size 1 --accumulation-steps 8 \
  --max-length 384 --max-chunks 8 --learning-rate 1e-5 \
  --patience 2 --seed 42 --require-cuda --gradient-checkpointing "$@"
