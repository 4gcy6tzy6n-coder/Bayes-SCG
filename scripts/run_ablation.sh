#!/usr/bin/env bash
set -euo pipefail

for shot in 5 10 20; do
  for seed in 42 43 44; do
    for noise in 0.0 0.2; do
      for method in ce scg; do
        python3 -m src.train \
          --dataset cifar10 \
          --shot "$shot" \
          --seed "$seed" \
          --method "$method" \
          --noise-ratio "$noise" \
          --epochs 50
      done
    done
  done
done
