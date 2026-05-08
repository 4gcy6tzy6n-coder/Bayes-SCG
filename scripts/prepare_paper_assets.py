from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scg.bayesian_governor import (
    HIGH_FLOOR,
    LATENT_STATES,
    LIKELIHOOD_TABLES,
    LOW_CEIL,
    DEFAULT_PRIOR,
)
from src.scg.decision_policy import (
    ACTION_WEIGHT,
    RISK_MATRIX,
    STATE_ACTION,
    STATE_BASE_WEIGHT,
)


OUT_DIR = ROOT / "results" / "paper_assets" / "tables"


def _write_table(df: pd.DataFrame, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    (OUT_DIR / f"{name}.md").write_text(_to_markdown(df), encoding="utf-8")
    (OUT_DIR / f"{name}.tex").write_text(
        df.to_latex(index=False, float_format="%.4f"),
        encoding="utf-8",
    )


def _to_markdown(df: pd.DataFrame) -> str:
    columns = [str(col) for col in df.columns]
    rows = []
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df.iterrows():
        values = []
        for col in df.columns:
            value = row[col]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows) + "\n"


def _format_mean_std(mean: float, std: float | None) -> str:
    if pd.isna(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def build_governor_reproducibility_tables() -> None:
    evidence = pd.DataFrame(
        [
            {
                "Evidence": "Conflict",
                "Low": f"[0, {LOW_CEIL:.2f})",
                "Medium": f"[{LOW_CEIL:.2f}, {HIGH_FLOOR:.2f})",
                "High": f"[{HIGH_FLOOR:.2f}, 1]",
                "Interpretation": "Neighborhood label disagreement",
            },
            {
                "Evidence": "Loss",
                "Low": f"[0, {LOW_CEIL:.2f})",
                "Medium": f"[{LOW_CEIL:.2f}, {HIGH_FLOOR:.2f})",
                "High": f"[{HIGH_FLOOR:.2f}, 1]",
                "Interpretation": "Warm-up normalized training loss",
            },
            {
                "Evidence": "Stability",
                "Low": f"[0, {LOW_CEIL:.2f})",
                "Medium": f"[{LOW_CEIL:.2f}, {HIGH_FLOOR:.2f})",
                "High": f"[{HIGH_FLOOR:.2f}, 1]",
                "Interpretation": "Fraction of warm-up epochs predicted correctly",
            },
        ]
    )
    _write_table(evidence, "table_bayesian_evidence_discretization")

    rows = []
    for evidence_name, table in LIKELIHOOD_TABLES.items():
        for level, probs in table.items():
            row = {"Evidence": evidence_name, "Level": level}
            for state, prob in zip(LATENT_STATES, probs):
                row[f"P(level|{state})"] = prob
            rows.append(row)
    _write_table(pd.DataFrame(rows), "table_bayesian_likelihoods")

    expected = pd.DataFrame(
        [
            {
                "Latent state": "clean",
                "Conflict": "low",
                "Loss": "low",
                "Stability": "high",
                "Expected behavior": "reliable sample",
            },
            {
                "Latent state": "boundary",
                "Conflict": "medium/high",
                "Loss": "medium/high",
                "Stability": "medium/high",
                "Expected behavior": "difficult but useful sample",
            },
            {
                "Latent state": "noisy",
                "Conflict": "high",
                "Loss": "high",
                "Stability": "low",
                "Expected behavior": "likely mislabeled sample",
            },
            {
                "Latent state": "rare",
                "Conflict": "high",
                "Loss": "low/medium",
                "Stability": "high",
                "Expected behavior": "atypical but valid sample",
            },
        ]
    )
    _write_table(expected, "table_bayesian_state_interpretation")

    config = pd.DataFrame(
        [
            {"Component": "Default prior", "Setting": str(DEFAULT_PRIOR)},
            {"Component": "Noise-aware prior", "Setting": "P(noisy) = noise_ratio; remaining mass follows default non-noisy proportions"},
            {"Component": "Conflict prior", "Setting": "log P(noisy|E) += 1.0 * conflict"},
            {"Component": "Rare boost", "Setting": "if conflict >= 0.6 and stability >= 0.7 and loss <= 0.6: log P(rare|E) += 1.0"},
            {"Component": "Training mode", "Setting": "posterior_weight"},
            {"Component": "Quarantine threshold", "Setting": "P(noisy|E) >= 0.85 for quarantine action"},
            {"Component": "Boundary base weight", "Setting": "0.6 in the main Bayes-SCG configuration"},
        ]
    )
    _write_table(config, "table_bayesian_governor_main_config")

    risk_rows = []
    for action, state_costs in RISK_MATRIX.items():
        row = {"Action": action}
        row.update({state: state_costs[state] for state in LATENT_STATES})
        row["Hard-action weight"] = ACTION_WEIGHT[action]
        risk_rows.append(row)
    _write_table(pd.DataFrame(risk_rows), "table_bayesian_risk_matrix")

    state_rows = []
    main_state_base_weight = dict(STATE_BASE_WEIGHT)
    main_state_base_weight["boundary"] = 0.6
    for state in LATENT_STATES:
        state_rows.append(
            {
                "MAP state": state,
                "Governance action": STATE_ACTION[state],
                "Posterior base weight": main_state_base_weight[state],
            }
        )
    _write_table(pd.DataFrame(state_rows), "table_posterior_weight_mapping")


def build_main_result_tables() -> None:
    main = pd.read_csv(ROOT / "results" / "eswa_summary" / "tables" / "eswa_20pct_noise_method_summary.csv")
    main = main[
        (main["dataset"].isin(["cifar10", "cifar100", "flowers102"]))
        & (main["shot"].isin([10, 20]))
        & (main["noise"].round(3) == 0.2)
        & (main["method"].isin(["ce", "gce", "sce", "scg", "bayes"]))
    ].copy()

    rows = []
    methods = ["ce", "gce", "sce", "scg", "bayes"]
    for (dataset, shot), group in main.groupby(["dataset", "shot"], sort=False):
        by_method = {row.method: row for row in group.itertuples(index=False)}
        row = {"Dataset": dataset, "Shot": int(shot)}
        for method in methods:
            if method in by_method:
                m = by_method[method]
                row[method.upper() if method != "bayes" else "Bayes-SCG"] = _format_mean_std(
                    float(m.accuracy_mean), m.accuracy_std
                )
            else:
                row[method.upper() if method != "bayes" else "Bayes-SCG"] = ""
        baseline_methods = [m for m in ["ce", "gce", "sce", "scg"] if m in by_method]
        best_baseline = max(baseline_methods, key=lambda m: by_method[m].accuracy_mean)
        bayes_acc = by_method["bayes"].accuracy_mean
        row["Best baseline"] = best_baseline.upper()
        row["Gain vs best"] = f"{bayes_acc - by_method[best_baseline].accuracy_mean:+.4f}"
        row["Bayes AUC"] = (
            f"{by_method['bayes'].noise_auc_mean:.4f}"
            if not pd.isna(by_method["bayes"].noise_auc_mean)
            else ""
        )
        rows.append(row)
    _write_table(pd.DataFrame(rows), "table_eswa_20pct_main_results")

    noise40 = pd.read_csv(ROOT / "results" / "eswa_noise40_summary" / "tables" / "eswa_40pct_noise_summary.csv")
    rows = []
    for (dataset, shot), group in noise40.groupby(["dataset", "shot"], sort=False):
        by_method = {row.method: row for row in group.itertuples(index=False)}
        row = {"Dataset": dataset, "Shot": int(shot), "Noise": "40%"}
        for method in ["ce", "scg", "bayes"]:
            m = by_method[method]
            row[method.upper() if method != "bayes" else "Bayes-SCG"] = _format_mean_std(
                float(m.accuracy_mean), m.accuracy_std
            )
        best_baseline = "ce" if by_method["ce"].accuracy_mean >= by_method["scg"].accuracy_mean else "scg"
        row["Gain vs best"] = f"{by_method['bayes'].accuracy_mean - by_method[best_baseline].accuracy_mean:+.4f}"
        row["SCG AUC"] = f"{by_method['scg'].noise_auc_mean:.4f}"
        row["Bayes AUC"] = f"{by_method['bayes'].noise_auc_mean:.4f}"
        rows.append(row)
    _write_table(pd.DataFrame(rows), "table_eswa_40pct_robustness")


def _select_case_rows(df: pd.DataFrame, action: str, n: int = 3) -> pd.DataFrame:
    subset = df[df["action"] == action].copy()
    if subset.empty:
        return subset
    if action == "normal":
        subset = subset.sort_values(["is_noisy", "p_clean", "weight"], ascending=[True, False, False])
    elif action == "downweight":
        subset = subset.sort_values(["p_boundary", "p_noisy", "conflict_score"], ascending=[False, False, False])
    elif action == "quarantine":
        subset = subset.sort_values(["is_noisy", "p_noisy", "conflict_score"], ascending=[False, False, False])
    elif action == "protect":
        subset = subset.sort_values(["is_noisy", "p_rare", "conflict_score"], ascending=[True, False, False])
    return subset.head(n)


def build_case_study_candidates() -> None:
    sample_file = ROOT / "results" / "flowers102_minimal" / "tables" / "samples_flowers102_20shot_noise0.2_seed42_bayes.csv"
    df = pd.read_csv(sample_file)
    selected = pd.concat(
        [_select_case_rows(df, action, n=3) for action in ["normal", "downweight", "quarantine", "protect"]],
        ignore_index=True,
    )
    if selected.empty:
        return
    selected["image_path"] = selected["original_index"].map(
        lambda idx: str(ROOT / "dataset" / "jpg" / f"image_{int(idx) + 1:05d}.jpg")
    )
    cols = [
        "action",
        "sample_id",
        "original_index",
        "image_path",
        "true_label",
        "noisy_label",
        "is_noisy",
        "conflict_score",
        "evidence_loss",
        "evidence_stability",
        "p_clean",
        "p_boundary",
        "p_noisy",
        "p_rare",
        "map_state",
        "weight",
    ]
    selected = selected[cols]
    _write_table(selected, "table_flowers102_case_study_candidates")


def build_threshold_sensitivity() -> None:
    sample_file = ROOT / "results" / "flowers102_minimal" / "tables" / "samples_flowers102_20shot_noise0.2_seed42_bayes.csv"
    df = pd.read_csv(sample_file)
    rows = []
    for threshold in [0.75, 0.85, 0.95]:
        action = df["map_state"].map(
            {
                "clean": "normal",
                "boundary": "downweight",
                "noisy": "quarantine",
                "rare": "protect",
            }
        )
        action = action.mask((action == "quarantine") & (df["p_noisy"] < threshold), "downweight")
        tmp = df.copy()
        tmp["threshold_action"] = action
        for group_name, group_df in [("clean", tmp[tmp["is_noisy"] == 0]), ("noisy", tmp[tmp["is_noisy"] == 1])]:
            counts = group_df["threshold_action"].value_counts(normalize=True)
            row = {"Threshold": threshold, "Group": group_name, "N": len(group_df)}
            for act in ["normal", "downweight", "quarantine", "protect"]:
                row[act] = float(counts.get(act, 0.0))
            rows.append(row)
    _write_table(pd.DataFrame(rows), "table_quarantine_threshold_sensitivity_flowers102_20shot")


def main() -> None:
    build_governor_reproducibility_tables()
    build_main_result_tables()
    build_case_study_candidates()
    build_threshold_sensitivity()
    print(f"Wrote paper assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
