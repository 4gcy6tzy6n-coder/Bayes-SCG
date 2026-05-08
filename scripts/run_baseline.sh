#!/usr/bin/env bash
set -euo pipefail

python3 -m src.train \
  --dataset cifar10 \
  --shot 10 \
  --seed 42 \
  --method ce \
  --noise-ratio 0.0 \
  --epochs 50
