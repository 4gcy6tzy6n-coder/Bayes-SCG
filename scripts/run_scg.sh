#!/usr/bin/env bash
set -euo pipefail

python3 -m src.train \
  --dataset cifar10 \
  --shot 10 \
  --seed 42 \
  --method scg \
  --noise-ratio 0.2 \
  --governance soft \
  --lam 0.5 \
  --w-min 0.2 \
  --k 5 \
  --epochs 50
