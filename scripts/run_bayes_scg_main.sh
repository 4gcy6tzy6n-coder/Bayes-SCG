#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-.venv/bin/python}"

"${PYTHON}" -m src.train \
  --dataset "${DATASET:-cifar10}" \
  --data-root "${DATA_ROOT:-./data}" \
  --shot "${SHOT:-10}" \
  --seed "${SEED:-42}" \
  --method bayes \
  --bayes-version main \
  --bayes-mode posterior_weight \
  --warmup-epochs "${WARMUP_EPOCHS:-5}" \
  --noise-ratio "${NOISE_RATIO:-0.2}" \
  --conflict-prior-alpha 1.0 \
  --rare-boost-beta 1.0 \
  --quarantine-threshold 0.85 \
  --bayes-boundary-weight 0.6 \
  --k "${K:-5}" \
  --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --output-dir "${OUTPUT_DIR:-./results/bayes_scg_main}"
