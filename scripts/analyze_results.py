#!/usr/bin/env python3
"""
Analyse Bayes-SCG experiment results.

Reads results/tables/metrics.csv and per-sample CSVs to produce:

  Experiment 1 — Classification comparison table
      CE vs SCG vs Bayes-SCG accuracy across noise levels.

  Experiment 2 — Noise detection ability
      conflict score vs P(noisy|E) precision/recall/AUC.

  Experiment 3 — Rare sample protection
      High-conflict clean samples: SCG weight vs Bayes-SCG weight.
"""

import csv
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "tables")


# ── helpers ────────────────────────────────────────────────────────────


def _read_metrics(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not os.path.exists(path):
        print(f"[WARN] metrics file not found: {path}", file=sys.stderr)
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _read_samples(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _safe_float(v: str, default: float = float("nan")) -> float:
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _fmt(v: float, decimals: int = 4) -> str:
    if np.isnan(v):
        return "  —   "
    return f"{v:.{decimals}f}"


# ═══════════════════════════════════════════════════════════════════════
# Experiment 1: Classification performance
# ═══════════════════════════════════════════════════════════════════════


def experiment_1(metrics_path: str) -> None:
    rows = _read_metrics(metrics_path)
    if not rows:
        print("No metrics found. Run experiments first.")
        return

    print("=" * 80)
    print(" Experiment 1: Classification performance")
    print("=" * 80)
    print()

    # Group by (shot, noise) → method → list of per-seed metrics.
    group: Dict[Tuple[int, float], Dict[str, List[Dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        if row.get("dataset") != "cifar10":
            continue
        shot = int(row["shot"])
        noise = _safe_float(row["noise"])
        method = row["method"]
        group[(shot, noise)][method].append(row)

    shots = sorted(set(k[0] for k in group))
    noises = sorted(set(k[1] for k in group))
    methods = ["ce", "scg", "bayes"]

    for shot in shots:
        print(f"--- CIFAR-10  {shot}-shot  (mean ± std over seeds) ---")
        print()
        header = f"{'Noise':>6s}"
        for m in methods:
            header += f"  {'CE' if m == 'ce' else 'SCG' if m == 'scg' else 'Bayes':>14s}"
        header += f"  {'Δ Bayes-CE':>13s}  {'Δ Bayes-SCG':>13s}"
        print(header)
        print("-" * len(header))

        for noise in noises:
            key = (shot, noise)
            if key not in group:
                continue
            line = f"{noise:6.1%}"
            accs: Dict[str, List[float]] = {}
            for method in methods:
                seeds_data = group[key].get(method, [])
                vals = [_safe_float(r["accuracy"]) for r in seeds_data]
                vals = [v for v in vals if not np.isnan(v)]
                if vals:
                    accs[method] = vals
                    line += f"  {np.mean(vals):.4f}±{np.std(vals):.3f}"
                else:
                    line += f"  {'—':>14s}"

            # Δ Bayes vs CE
            if "bayes" in accs and "ce" in accs:
                delta_ce = np.mean(accs["bayes"]) - np.mean(accs["ce"])
                line += f"  {delta_ce:+.4f}"
            else:
                line += f"  {'—':>13s}"

            # Δ Bayes vs SCG
            if "bayes" in accs and "scg" in accs:
                delta_scg = np.mean(accs["bayes"]) - np.mean(accs["scg"])
                line += f"  {delta_scg:+.4f}"
            else:
                line += f"  {'—':>13s}"

            print(line)
        print()

    # ── compact summary table ───────────────────────────────────────
    print("Compact summary (mean accuracy):")
    print()
    print(f"{'Shot':>5s}  {'Noise':>6s}  {'CE':>8s}  {'SCG':>8s}  {'Bayes':>8s}  {'Gain/SCG':>10s}")
    print("-" * 55)
    for shot in shots:
        for noise in noises:
            key = (shot, noise)
            if key not in group:
                continue
            vals = {}
            for method in methods:
                seeds_data = group[key].get(method, [])
                acc = [_safe_float(r["accuracy"]) for r in seeds_data]
                acc = [v for v in acc if not np.isnan(v)]
                vals[method] = np.mean(acc) if acc else float("nan")
            gain = vals["bayes"] - vals["scg"] if "bayes" in vals and "scg" in vals else float("nan")
            print(
                f"{shot:5d}  {noise:6.1%}  "
                f"{_fmt(vals.get('ce', float('nan'))):>8s}  "
                f"{_fmt(vals.get('scg', float('nan'))):>8s}  "
                f"{_fmt(vals.get('bayes', float('nan'))):>8s}  "
                f"{_fmt(gain):>10s}"
            )
    print()


# ═══════════════════════════════════════════════════════════════════════
# Experiment 2: Noise detection
# ═══════════════════════════════════════════════════════════════════════


def experiment_2(metrics_path: str) -> None:
    rows = _read_metrics(metrics_path)
    if not rows:
        return

    print("=" * 80)
    print(" Experiment 2: Noise detection ability")
    print("=" * 80)
    print()

    # Filter for SCG and Bayes methods at noise > 0.
    scg_rows = [r for r in rows if r.get("method") == "scg" and _safe_float(r.get("noise", "0")) > 0]
    bayes_rows = [r for r in rows if r.get("method") == "bayes" and _safe_float(r.get("noise", "0")) > 0]

    print(f"{'Method':>7s}  {'Noise':>6s}  {'Shot':>5s}  {'Seed':>5s}  {'Precision':>10s}  {'Recall':>10s}  {'AUC':>10s}")
    print("-" * 68)

    def _print_detection(label: str, r: Dict[str, str]) -> None:
        print(
            f"{label:>7s}  "
            f"{_safe_float(r.get('noise', '0')):6.1%}  "
            f"{r.get('shot', '—'):>5s}  "
            f"{r.get('seed', '—'):>5s}  "
            f"{_fmt(_safe_float(r.get('noise_precision', ''))):>10s}  "
            f"{_fmt(_safe_float(r.get('noise_recall', ''))):>10s}  "
            f"{_fmt(_safe_float(r.get('noise_auc', ''))):>10s}"
        )

    for r in scg_rows:
        _print_detection("SCG", r)
    for r in bayes_rows:
        _print_detection("Bayes", r)
    print()

    # Aggregate comparison.
    if scg_rows and bayes_rows:
        scg_aucs = [_safe_float(r["noise_auc"]) for r in scg_rows]
        bayes_aucs = [_safe_float(r["noise_auc"]) for r in bayes_rows]
        scg_aucs = [a for a in scg_aucs if not np.isnan(a)]
        bayes_aucs = [a for a in bayes_aucs if not np.isnan(a)]

        print("Summary (noise detection AUC):")
        if scg_aucs:
            print(f"  SCG (conflict score):    mean AUC = {np.mean(scg_aucs):.4f} ± {np.std(scg_aucs):.4f}")
        if bayes_aucs:
            print(f"  Bayes (P(noisy|E)):      mean AUC = {np.mean(bayes_aucs):.4f} ± {np.std(bayes_aucs):.4f}")
        if scg_aucs and bayes_aucs:
            delta = np.mean(bayes_aucs) - np.mean(scg_aucs)
            print(f"  Δ (Bayes − SCG):         {delta:+.4f}")
            if delta > 0:
                print("  ✓ Bayesian fusion improves noise detection over conflict score alone.")
            else:
                print("  ✗ No improvement — check likelihood table calibration.")
        print()


# ═══════════════════════════════════════════════════════════════════════
# Experiment 3: Rare sample protection
# ═══════════════════════════════════════════════════════════════════════


def experiment_3(metrics_path: str) -> None:
    rows = _read_metrics(metrics_path)
    if not rows:
        return

    print("=" * 80)
    print(" Experiment 3: Rare sample protection")
    print("=" * 80)
    print()

    bayes_rows = [r for r in rows if r.get("method") == "bayes"]
    scg_rows = [r for r in rows if r.get("method") == "scg"]

    if not bayes_rows:
        print("No Bayes-SCG results found. Run Bayes experiments first.")
        return
    if not scg_rows:
        print("No SCG results found for baseline comparison.")
        return

    # For Bayes-SCG runs, load per-sample CSVs and identify high-conflict clean samples.
    for br in bayes_rows:
        shot = br.get("shot", "?")
        noise = br.get("noise", "?")
        seed = br.get("seed", "?")
        sample_path = os.path.join(
            RESULTS_DIR,
            f"samples_cifar10_{shot}shot_noise{noise}_seed{seed}_bayes.csv",
        )
        samples = _read_samples(sample_path)
        if not samples:
            continue

        # Also load the corresponding SCG sample file.
        scg_path = os.path.join(
            RESULTS_DIR,
            f"samples_cifar10_{shot}shot_noise{noise}_seed{seed}_scg.csv",
        )
        scg_samples = _read_samples(scg_path)

        # Identify high-conflict clean samples (conflict > 0.5, is_noisy=0).
        high_conflict_clean = [
            s for s in samples
            if _safe_float(s.get("conflict_score", "0")) > 0.5
            and int(s.get("is_noisy", "0")) == 0
        ]

        if not high_conflict_clean:
            print(
                f"  shot={shot} noise={noise} seed={seed}: "
                f"no high-conflict clean samples found."
            )
            continue

        # For these samples, compare SCG weight vs Bayes weight.
        bayes_weights = [_safe_float(s["weight"]) for s in high_conflict_clean]
        bayes_conflicts = [_safe_float(s["conflict_score"]) for s in high_conflict_clean]

        # Build lookup for SCG weights by sample_id.
        scg_weight_map: Dict[str, float] = {}
        for s in scg_samples:
            scg_weight_map[s["sample_id"]] = _safe_float(s.get("weight", "1.0"))

        scg_weights = [
            scg_weight_map.get(s["sample_id"], 1.0)
            for s in high_conflict_clean
        ]

        print(f"  shot={shot}  noise={noise}  seed={seed}")
        print(f"    high-conflict clean samples: {len(high_conflict_clean)}")
        print(f"    mean conflict score:        {np.mean(bayes_conflicts):.4f}")
        print(f"    SCG mean weight:             {np.mean(scg_weights):.4f}")
        print(f"    Bayes-SCG mean weight:       {np.mean(bayes_weights):.4f}")
        delta = np.mean(bayes_weights) - np.mean(scg_weights)
        print(f"    Δ weight (Bayes − SCG):      {delta:+.4f}")
        if delta > 0.05:
            print("    ✓ Bayes-SCG protects rare samples (higher weight than SCG).")
        elif delta < -0.05:
            print("    ✗ Bayes-SCG under-weights rare samples compared to SCG.")
        else:
            print("    ≈ Similar weighting between SCG and Bayes-SCG.")

        # Show distribution of MAP states for these samples.
        map_states = defaultdict(int)
        for s in high_conflict_clean:
            map_states[s.get("map_state", "?")] += 1
        print(f"    MAP state distribution: {dict(map_states)}")
        print()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════


def main() -> None:
    metrics_path = os.path.join(RESULTS_DIR, "metrics.csv")

    if not os.path.exists(metrics_path):
        print(
            f"No metrics file at {metrics_path}.\n"
            "Run experiments first:\n"
            "  bash scripts/run_full_ablation.sh",
            file=sys.stderr,
        )
        sys.exit(1)

    experiment_1(metrics_path)
    experiment_2(metrics_path)
    experiment_3(metrics_path)


if __name__ == "__main__":
    main()
