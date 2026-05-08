#!/usr/bin/env bash
# ============================================================
# Bayes-SCG Full Ablation Matrix
# ============================================================
# 2 shots × 3 noise ratios × 3 seeds × 3 methods = 54 runs
#
# Methods:  ce (baseline), scg (original), bayes (ours)
# Shots:    10, 20
# Noise:    0%, 20%, 40%
# Seeds:    42, 43, 44
#
# Output:   results/tables/metrics.csv
#           results/tables/samples_*.csv (per-sample records)
# ============================================================
set -euo pipefail

echo "============================================"
echo " Bayes-SCG Full Ablation (54 experiments)"
echo "============================================"
echo ""

EXP_COUNT=0
TOTAL=54

for shot in 10 20; do
  for noise in 0.0 0.2 0.4; do
    for seed in 42 43 44; do
      for method in ce scg bayes; do

        EXP_COUNT=$((EXP_COUNT + 1))
        echo "[${EXP_COUNT}/${TOTAL}] shot=${shot} noise=${noise} seed=${seed} method=${method}"

        ARGS=(
          --dataset cifar10
          --shot "$shot"
          --noise-ratio "$noise"
          --seed "$seed"
          --method "$method"
          --epochs 50
        )

        # SCG-specific args.
        if [ "$method" = "scg" ]; then
          ARGS+=(--governance soft --lam 0.5 --w-min 0.2 --k 5)
        fi

        # Bayes-specific args.
        if [ "$method" = "bayes" ]; then
          ARGS+=(
            --bayes-mode posterior_weight
            --warmup-epochs 5
            --k 5
          )
        fi

        python3 -m src.train "${ARGS[@]}"

      done
    done
  done
done

echo ""
echo "============================================"
echo " All ${TOTAL} experiments complete."
echo " Results: results/tables/metrics.csv"
echo "============================================"
