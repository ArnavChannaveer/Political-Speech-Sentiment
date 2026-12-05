#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# FITTING: this script is supplied for the owner to launch manually.
exec .venv/bin/speeches train-transformer \
  --data data/processed/congress114 --output models/distilroberta-c114 \
  --base-model pretrained/distilroberta-base \
  --epochs 10 --batch-size 1 --accumulation-steps 8 \
  --max-length 384 --max-chunks 8 --learning-rate 1e-5 \
  --patience 2 --seed 42 --require-cuda "$@"
