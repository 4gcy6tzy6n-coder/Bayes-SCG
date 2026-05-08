from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "CE": "#8da0cb",
    "SCG": "#fc8d62",
    "Bayes-SCG": "#66c2a5",
    "SCG conflict score": "#fc8d62",
    "Bayes posterior": "#66c2a5",
    "normal": "#4daf4a",
    "downweight": "#377eb8",
    "quarantine": "#e41a1c",
    "protect": "#984ea3",
    "10-shot": "#80b1d3",
    "20-shot": "#fb8072",
}


def savefig(fig, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_main_performance() -> None:
    data = pd.DataFrame([
        ("CIFAR-10\n10-shot", 0.2364, 0.2420, 0.2520),
        ("CIFAR-10\n20-shot", 0.2572, 0.2659, 0.2859),
        ("CIFAR-100\n10-shot", 0.0967, 0.1034, 0.1046),
        ("CIFAR-100\n20-shot", 0.1291, 0.1414, 0.1454),
        ("Flowers-102\n10-shot", 0.7848, 0.7835, 0.7887),
        ("Flowers-102\n20-shot", 0.8614, 0.8640, 0.8704),
    ], columns=["setting", "CE", "SCG", "Bayes-SCG"])

    x = np.arange(len(data))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for offset, method in zip([-width, 0, width], ["CE", "SCG", "Bayes-SCG"]):
        bars = ax.bar(
            x + offset,
            data[method],
            width,
            label=method,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7, rotation=90)

    ax.set_title("Main Performance Comparison under 20% Label Noise")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(data["setting"])
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper left", frameon=False)
    savefig(fig, "fig3_main_performance_20pct_noise")


def plot_fig4_auc_comparison() -> None:
    # CIFAR-100 10-shot has full AUC values in the final CSV and is included.
    data = pd.DataFrame([
        ("CIFAR-10\n10-shot", 0.8300, 0.7758),
        ("CIFAR-10\n20-shot", 0.8698, 0.8063),
        ("CIFAR-100\n10-shot", 0.7571, 0.7578),
        ("CIFAR-100\n20-shot", 0.7920, 0.8155),
        ("Flowers-102\n10-shot", 0.9056, 0.9584),
        ("Flowers-102\n20-shot", 0.9314, 0.9938),
    ], columns=["setting", "SCG conflict score", "Bayes posterior"])

    x = np.arange(len(data))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for offset, method in zip([-width / 2, width / 2], ["SCG conflict score", "Bayes posterior"]):
        bars = ax.bar(
            x + offset,
            data[method],
            width,
            label=method,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, rotation=90)

    ax.set_title("Noisy-Sample Detection AUC Comparison")
    ax.set_ylabel("Noisy-sample detection AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(data["setting"])
    ax.set_ylim(0.65, 1.03)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, loc="upper left", frameon=False)
    savefig(fig, "fig4_noisy_detection_auc")


def _action_rows() -> pd.DataFrame:
    c10 = pd.read_csv("results/bayes_v3/tables/action_distribution_summary.csv")
    c10 = c10[(c10["dataset"] == "cifar10") & (c10["shot"] == 20) & (c10["noise"] == 0.2)]
    c10 = c10.rename(columns={
        "normal_rate": "normal",
        "downweight_rate": "downweight",
        "quarantine_rate": "quarantine",
        "protect_rate": "protect",
    })
    c10["setting"] = "CIFAR-10\n20-shot"

    c100 = pd.read_csv("results/cifar100_main/tables/cifar100_bayes_action_distribution_summary.csv")
    c100 = c100[(c100["dataset"] == "cifar100") & (c100["shot"] == 20) & (c100["noise"] == 0.2)]
    c100["setting"] = "CIFAR-100\n20-shot"

    flowers = pd.read_csv("results/flowers102_minimal/tables/flowers102_bayes_action_distribution_summary.csv")
    flowers = flowers[(flowers["dataset"] == "flowers102") & (flowers["shot"] == 20) & (flowers["noise"] == 0.2)]
    flowers["setting"] = "Flowers-102\n20-shot"

    cols = ["setting", "group", "normal", "downweight", "quarantine", "protect"]
    all_rows = pd.concat([c10[cols], c100[cols], flowers[cols]], ignore_index=True)
    return all_rows[all_rows["group"].isin(["clean", "noisy"])]


def plot_fig5_action_distribution() -> None:
    data = _action_rows()
    settings = ["CIFAR-10\n20-shot", "CIFAR-100\n20-shot", "Flowers-102\n20-shot"]
    groups = ["clean", "noisy"]
    actions = ["normal", "downweight", "quarantine", "protect"]

    labels = []
    rows = []
    for setting in settings:
        for group in groups:
            rows.append(data[(data["setting"] == setting) & (data["group"] == group)].iloc[0])
            labels.append(f"{setting}\n{group.capitalize()}")
    plot_df = pd.DataFrame(rows)

    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    bottom = np.zeros(len(plot_df))
    for action in actions:
        values = plot_df[action].to_numpy(dtype=float)
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=action.capitalize(),
            color=COLORS[action],
            edgecolor="white",
            linewidth=0.7,
        )
        bottom += values

    for sep in [1.5, 3.5]:
        ax.axvline(sep, color="#444444", linewidth=0.8, alpha=0.35)

    ax.set_title("Action Distribution: Clean vs Noisy Samples")
    ax.set_ylabel("Action proportion")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    savefig(fig, "fig5_action_distribution_clean_vs_noisy")


def plot_fig6_ablation() -> None:
    data = pd.read_csv("results/flowers102_ablation/tables/flowers102_ablation_summary.csv")
    order = ["full", "w/o conflict prior", "w/o stability"]
    labels = ["Full", "w/o conflict\nprior", "w/o\nstability"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True)
    width = 0.34
    x = np.arange(len(order))
    for ax, metric, title, ylim in [
        (axes[0], "accuracy", "Accuracy", (0.77, 0.88)),
        (axes[1], "noise_auc", "Noisy-sample AUC", (0.93, 1.01)),
    ]:
        for offset, shot in zip([-width / 2, width / 2], [10, 20]):
            vals = [
                float(data[(data["shot"] == shot) & (data["variant"] == variant)][metric].iloc[0])
                for variant in order
            ]
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=f"{shot}-shot",
                color=COLORS[f"{shot}-shot"],
                edgecolor="white",
                linewidth=0.8,
            )
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8, rotation=90)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Score")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Ablation Study on Oxford Flowers-102", y=1.04, fontsize=12)
    savefig(fig, "fig6_flowers102_ablation")


def main() -> None:
    plot_fig3_main_performance()
    plot_fig4_auc_comparison()
    plot_fig5_action_distribution()
    plot_fig6_ablation()
    print(f"Saved figures to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
