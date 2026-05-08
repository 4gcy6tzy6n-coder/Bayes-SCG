#!/usr/bin/env bash
set -euo pipefail

for method in ce scg; do
  python3 -m src.train \
    --dataset cifar10 \
    --shot 10 \
    --seed 42 \
    --method "$method" \
    --noise-ratio 0.2 \
    --epochs 50
done
