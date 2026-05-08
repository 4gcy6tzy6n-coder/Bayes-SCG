import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-csv", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.samples_csv)
    output = args.output or os.path.join("results", "figures", "conflict_score_distribution.png")
    os.makedirs(os.path.dirname(output), exist_ok=True)

    clean = df[df["is_noisy"] == 0]["conflict_score"]
    noisy = df[df["is_noisy"] == 1]["conflict_score"]
    plt.figure(figsize=(6, 4))
    plt.hist(clean, bins=20, alpha=0.7, label="clean", density=True)
    if len(noisy) > 0:
        plt.hist(noisy, bins=20, alpha=0.7, label="noisy", density=True)
    plt.xlabel("Conflict score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    print(output)


if __name__ == "__main__":
    main()
