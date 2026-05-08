#!/usr/bin/env bash
# ============================================================
# Bayes-SCG Smoke Test — 4 experiments, end-to-end validation.
# Run BEFORE the full 54-run ablation.
#
# Hardware: Mac MPS or CUDA GPU recommended.
# Duration: ~5-10 min on MPS (ResNet18, 50 epochs).
# ============================================================
set -euo pipefail

echo "=== Bayes-SCG Smoke Test (4 runs, 50 epochs each) ==="
echo ""

# 1. CE baseline, clean 10-shot.
echo "[1/4] CE baseline (clean)"
python3 -m src.train \
  --dataset cifar10 --shot 10 --seed 42 --method ce \
  --noise-ratio 0.0 --epochs 50

# 2. SCG baseline, 20% noise.
echo "[2/4] SCG baseline (20% noise)"
python3 -m src.train \
  --dataset cifar10 --shot 10 --seed 42 --method scg \
  --noise-ratio 0.2 --governance soft --lam 0.5 --w-min 0.2 --k 5 \
  --epochs 50

# 3. Bayes-SCG soft-posterior mode, 20% noise.
echo "[3/4] Bayes-SCG posterior_weight (20% noise)"
python3 -m src.train \
  --dataset cifar10 --shot 10 --seed 42 --method bayes \
  --bayes-mode posterior_weight --warmup-epochs 5 \
  --noise-ratio 0.2 --k 5 --epochs 50

# 4. Bayes-SCG hard-action mode, 20% noise.
echo "[4/4] Bayes-SCG action (20% noise)"
python3 -m src.train \
  --dataset cifar10 --shot 10 --seed 42 --method bayes \
  --bayes-mode action --warmup-epochs 5 \
  --noise-ratio 0.2 --k 5 --epochs 50

echo ""
echo "=== Smoke test complete. ==="
echo "Check: results/tables/metrics.csv"
echo "Check: results/tables/samples_*.csv"
echo ""
echo "If all looks good, run:  bash scripts/run_full_ablation.sh"
