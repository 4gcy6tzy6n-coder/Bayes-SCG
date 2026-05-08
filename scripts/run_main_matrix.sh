#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-cifar10}"
SHOTS="${SHOTS:-5 10 20}"
NOISES="${NOISES:-0.0 0.2}"
SEEDS="${SEEDS:-42 43 44}"
METHODS="${METHODS:-ce scg bayes}"
OUTPUT_DIR="${OUTPUT_DIR:-./results/main_matrix}"
DATA_ROOT="${DATA_ROOT:-./data}"
PYTHON="${PYTHON:-.venv/bin/python}"

for dataset in ${DATASETS}; do
  for shot in ${SHOTS}; do
    for noise in ${NOISES}; do
      for seed in ${SEEDS}; do
        for method in ${METHODS}; do
          echo "RUN dataset=${dataset} shot=${shot} noise=${noise} seed=${seed} method=${method}"
          if [[ "${method}" == "bayes" ]]; then
            "${PYTHON}" -m src.train \
              --dataset "${dataset}" \
              --data-root "${DATA_ROOT}" \
              --shot "${shot}" \
              --seed "${seed}" \
              --method bayes \
              --bayes-version main \
              --bayes-mode posterior_weight \
              --warmup-epochs "${WARMUP_EPOCHS:-5}" \
              --noise-ratio "${noise}" \
              --conflict-prior-alpha 1.0 \
              --rare-boost-beta 1.0 \
              --quarantine-threshold 0.85 \
              --bayes-boundary-weight 0.6 \
              --k "${K:-5}" \
              --epochs "${EPOCHS:-50}" \
              --batch-size "${BATCH_SIZE:-64}" \
              --lr "${LR:-0.001}" \
              --weight-decay "${WEIGHT_DECAY:-0.0005}" \
              --num-workers "${NUM_WORKERS:-2}" \
              --output-dir "${OUTPUT_DIR}"
          else
            "${PYTHON}" -m src.train \
              --dataset "${dataset}" \
              --data-root "${DATA_ROOT}" \
              --shot "${shot}" \
              --seed "${seed}" \
              --method "${method}" \
              --noise-ratio "${noise}" \
              --k "${K:-5}" \
              --epochs "${EPOCHS:-50}" \
              --batch-size "${BATCH_SIZE:-64}" \
              --lr "${LR:-0.001}" \
              --weight-decay "${WEIGHT_DECAY:-0.0005}" \
              --gce-q "${GCE_Q:-0.7}" \
              --sce-alpha "${SCE_ALPHA:-0.1}" \
              --sce-beta "${SCE_BETA:-1.0}" \
              --num-workers "${NUM_WORKERS:-2}" \
              --output-dir "${OUTPUT_DIR}"
          fi
        done
      done
    done
  done
done
