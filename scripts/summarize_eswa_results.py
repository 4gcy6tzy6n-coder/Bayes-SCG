#!/usr/bin/env python3
"""Aggregate ESWA-oriented experiment metrics into paper-ready CSV tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        nargs="+",
        required=True,
        help="Input metrics.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/eswa_summary/tables",
        help="Directory for aggregated CSV files.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.2,
        help="Noise ratio to retain for the main noisy result table.",
    )
    return parser.parse_args()


def load_metrics(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        frames.append(pd.read_csv(csv_path))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(["dataset", "shot", "noise", "seed", "method"], keep="last")
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["dataset", "shot", "noise", "method"], dropna=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            noise_auc_mean=("noise_auc", "mean"),
            noise_auc_std=("noise_auc", "std"),
            train_time_mean=("train_time", "mean"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    return grouped


def add_method_order(df: pd.DataFrame) -> pd.DataFrame:
    order = {"ce": 0, "gce": 1, "sce": 2, "scg": 3, "bayes": 4}
    dataset_order = {"cifar10": 0, "cifar100": 1, "flowers102": 2}
    out = df.copy()
    out["_dataset_order"] = out["dataset"].map(dataset_order).fillna(99)
    out["_method_order"] = out["method"].map(order).fillna(99)
    out = out.sort_values(["_dataset_order", "shot", "noise", "_method_order"])
    return out.drop(columns=["_dataset_order", "_method_order"])


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_metrics(args.metrics)
    raw.to_csv(output_dir / "eswa_combined_metrics.csv", index=False)

    summary = add_method_order(summarize(raw))
    summary.to_csv(output_dir / "eswa_method_summary.csv", index=False)

    noisy = summary[summary["noise"].round(6) == round(args.noise, 6)]
    noisy.to_csv(output_dir / "eswa_20pct_noise_method_summary.csv", index=False)

    print(noisy.to_string(index=False))


if __name__ == "__main__":
    main()
