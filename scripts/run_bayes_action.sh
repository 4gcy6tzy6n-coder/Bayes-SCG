#!/usr/bin/env bash
set -euo pipefail

# Bayes-SCG with hard action selection (risk-minimising decision).
python3 -m src.train \
  --dataset cifar10 \
  --shot 10 \
  --seed 42 \
  --method bayes \
  --bayes-mode action \
  --warmup-epochs 5 \
  --noise-ratio 0.2 \
  --k 5 \
  --epochs 50
