import argparse
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.datasets.dataloader import build_fewshot_loaders
from src.evaluate import evaluate
from src.models.factory import build_model
from src.scg.bayes_weighted_loss import bayes_weighted_cross_entropy
from src.scg.bayesian_governor import BayesianGovernor
from src.scg.conflict_score import compute_conflict_score, noise_detection_metrics
from src.scg.decision_policy import DecisionPolicy
from src.scg.embedding_extractor import extract_embeddings
from src.scg.evidence_collector import EvidenceCollector
from src.scg.robust_loss import generalized_cross_entropy, symmetric_cross_entropy
from src.scg.sample_governor import conflict_to_weight
from src.scg.weighted_loss import weighted_cross_entropy
from src.utils import append_csv, get_device, load_config, set_seed, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--shot", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--noise-ratio", type=float, default=None)
    parser.add_argument(
        "--method",
        choices=["ce", "gce", "sce", "scg", "bayes"],
        default=None,
    )
    parser.add_argument(
        "--governance",
        choices=["soft", "three_zone", "hard_filter"],
        default=None,
    )
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--w-min", type=float, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-pretrained-embeddings", action="store_true")
    parser.add_argument("--gce-q", type=float, default=None)
    parser.add_argument("--sce-alpha", type=float, default=None)
    parser.add_argument("--sce-beta", type=float, default=None)
    # Bayes-SCG specific.
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument(
        "--bayes-mode",
        choices=["posterior_weight", "action"],
        default=None,
    )
    parser.add_argument(
        "--bayes-version",
        choices=["v1", "v2", "main"],
        default=None,
    )
    parser.add_argument("--conflict-prior-alpha", type=float, default=None)
    parser.add_argument("--rare-boost-beta", type=float, default=None)
    parser.add_argument("--rare-conflict-threshold", type=float, default=None)
    parser.add_argument("--rare-stability-threshold", type=float, default=None)
    parser.add_argument("--rare-loss-threshold", type=float, default=None)
    parser.add_argument("--quarantine-threshold", type=float, default=None)
    parser.add_argument("--bayes-boundary-weight", type=float, default=None)
    parser.add_argument("--disable-stability-evidence", action="store_true")
    return parser.parse_args()


def defaults() -> Dict:
    return {
        "dataset": "cifar10",
        "data_root": "./data",
        "shot": 10,
        "seed": 42,
        "num_classes": 10,
        "model": "resnet18",
        "model_pretrained": False,
        "epochs": 50,
        "batch_size": 64,
        "lr": 0.001,
        "weight_decay": 0.0005,
        "noise_ratio": 0.0,
        "method": "ce",
        "governance": "soft",
        "lam": 0.5,
        "w_min": 0.2,
        "k": 5,
        "num_workers": 2,
        "output_dir": "./results",
        "pretrained_embeddings": True,
        "gce_q": 0.7,
        "sce_alpha": 0.1,
        "sce_beta": 1.0,
        # Bayes-SCG defaults.
        "warmup_epochs": 5,
        "bayes_mode": "posterior_weight",
        "bayes_version": "v1",
        "conflict_prior_alpha": 0.0,
        "rare_boost_beta": 0.0,
        "rare_conflict_threshold": 0.6,
        "rare_stability_threshold": 0.7,
        "rare_loss_threshold": 0.6,
        "quarantine_threshold": 0.0,
        "bayes_boundary_weight": 0.5,
        "use_stability_evidence": True,
    }


def merged_config(args: argparse.Namespace) -> Dict:
    cfg = defaults()
    if args.config:
        cfg.update(load_config(args.config))
    explicit_keys = {
        key for key, value in vars(args).items()
        if value is not None and key not in {
            "config",
            "no_pretrained_embeddings",
            "model_pretrained",
            "disable_stability_evidence",
        }
    }
    for key, value in vars(args).items():
        if key in {
            "config",
            "no_pretrained_embeddings",
            "model_pretrained",
            "disable_stability_evidence",
        }:
            continue
        if value is not None:
            cfg[key] = value
    if args.no_pretrained_embeddings:
        cfg["pretrained_embeddings"] = False
    if getattr(args, "model_pretrained", False):
        cfg["model_pretrained"] = True
    if getattr(args, "disable_stability_evidence", False):
        cfg["use_stability_evidence"] = False
    if cfg["dataset"] == "cifar10":
        cfg["num_classes"] = 10
    elif cfg["dataset"] == "cifar100":
        cfg["num_classes"] = 100
    elif cfg["dataset"] == "flowers102":
        cfg["num_classes"] = 102
        cfg["model_pretrained"] = True
    if cfg.get("bayes_version") in {"v2", "main"}:
        if "conflict_prior_alpha" not in explicit_keys:
            cfg["conflict_prior_alpha"] = 1.0
        if "rare_boost_beta" not in explicit_keys:
            cfg["rare_boost_beta"] = 1.0
        boundary_weight = float(cfg.get("bayes_boundary_weight", 0.5))
        if "bayes_boundary_weight" not in explicit_keys and boundary_weight == 0.5:
            cfg["bayes_boundary_weight"] = 0.6
    if cfg.get("bayes_version") == "v2":
        if "quarantine_threshold" not in explicit_keys:
            cfg["quarantine_threshold"] = 0.65
    elif cfg.get("bayes_version") == "main":
        if "quarantine_threshold" not in explicit_keys:
            cfg["quarantine_threshold"] = 0.85
    return cfg


# ── shared helpers ─────────────────────────────────────────────────────


def _build_sample_rows_ce(
    split_indices, clean_labels, noisy_labels, is_noisy, sample_weights
) -> List[Dict]:
    rows = []
    for i, (orig_idx, clean, noisy, weight, noisy_flag) in enumerate(
        zip(split_indices, clean_labels, noisy_labels, sample_weights, is_noisy)
    ):
        rows.append(
            {
                "sample_id": i,
                "original_index": int(orig_idx),
                "true_label": clean,
                "noisy_label": noisy,
                "conflict_score": float("nan"),
                "weight": float(weight),
                "is_noisy": int(noisy_flag),
            }
        )
    return rows


def _build_sample_rows_scg(
    split_indices,
    clean_labels,
    noisy_labels,
    conflict_scores,
    sample_weights,
    is_noisy,
) -> List[Dict]:
    rows = []
    for i, (orig_idx, clean, noisy, score, weight, noisy_flag) in enumerate(
        zip(split_indices, clean_labels, noisy_labels, conflict_scores, sample_weights, is_noisy)
    ):
        rows.append(
            {
                "sample_id": i,
                "original_index": int(orig_idx),
                "true_label": clean,
                "noisy_label": noisy,
                "conflict_score": float(score),
                "weight": float(weight),
                "is_noisy": int(noisy_flag),
            }
        )
    return rows


def _build_sample_rows_bayes(
    split_indices,
    clean_labels,
    noisy_labels,
    conflict_scores,
    evidence_vectors,
    posterior_results,
    decision_results,
    is_noisy,
) -> List[Dict]:
    rows = []
    for i, (orig_idx, clean, noisy, score, ev, post, dec, noisy_flag) in enumerate(
        zip(
            split_indices,
            clean_labels,
            noisy_labels,
            conflict_scores,
            evidence_vectors,
            posterior_results,
            decision_results,
            is_noisy,
        )
    ):
        rows.append(
            {
                "sample_id": i,
                "original_index": int(orig_idx),
                "true_label": clean,
                "noisy_label": noisy,
                "conflict_score": float(score),
                "evidence_loss": ev.loss,
                "evidence_stability": ev.stability,
                "p_clean": post.probs["clean"],
                "p_boundary": post.probs["boundary"],
                "p_noisy": post.probs["noisy"],
                "p_rare": post.probs["rare"],
                "map_state": post.map_state,
                "action": dec.action,
                "weight": dec.weight,
                "is_noisy": int(noisy_flag),
            }
        )
    return rows


# ── training loops ─────────────────────────────────────────────────────


def _train_epochs(
    model,
    train_loader,
    optimizer,
    device,
    epochs: int,
    weights_tensor: Optional[torch.Tensor],
    method: str,
    n_train: int,
    start_epoch: int = 0,
    loss_config: Optional[Dict] = None,
) -> None:
    """Standard training loop for CE and SCG methods."""
    loss_config = loss_config or {}
    for epoch in range(epochs):
        model.train()
        running = 0.0
        epoch_label = start_epoch + epoch + 1
        for images, labels, indices in tqdm(
            train_loader,
            desc=f"epoch {epoch_label}",
            leave=False,
        ):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if method in ("scg", "bayes") and weights_tensor is not None:
                batch_weights = weights_tensor[indices.to(device)]
                loss = weighted_cross_entropy(logits, labels, batch_weights)
            elif method == "gce":
                loss = generalized_cross_entropy(
                    logits, labels, q=float(loss_config.get("gce_q", 0.7))
                )
            elif method == "sce":
                loss = symmetric_cross_entropy(
                    logits,
                    labels,
                    alpha=float(loss_config.get("sce_alpha", 0.1)),
                    beta=float(loss_config.get("sce_beta", 1.0)),
                )
            else:
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * images.size(0)
        if (epoch_label) % 10 == 0 or epoch_label == 1:
            print(f"epoch={epoch_label} train_loss={running / n_train:.4f}")


def _warmup_epochs(
    model,
    train_loader,
    optimizer,
    device,
    warmup_epochs: int,
    collector: EvidenceCollector,
    n_train: int,
) -> None:
    """Warmup training: standard CE + per-sample evidence collection."""
    for epoch in range(warmup_epochs):
        model.train()
        running = 0.0
        for images, labels, indices in tqdm(
            train_loader,
            desc=f"warmup epoch {epoch + 1}/{warmup_epochs}",
            leave=False,
        ):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)

            # Per-sample loss for evidence collection.
            with torch.no_grad():
                per_sample_loss = (
                    F.cross_entropy(logits, labels, reduction="none")
                    .detach()
                    .cpu()
                    .numpy()
                )
                per_sample_correct = (
                    (logits.argmax(dim=1) == labels).detach().cpu().numpy()
                )
                batch_indices_np = indices.detach().cpu().numpy()
            collector.record_batch(
                per_sample_loss, per_sample_correct, batch_indices_np
            )

            # Train with standard CE.
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * images.size(0)

        collector.finish_epoch()
        print(
            f"warmup epoch={epoch + 1}/{warmup_epochs} "
            f"train_loss={running / n_train:.4f}"
        )


# ── main experiment runner ─────────────────────────────────────────────


def train_one(cfg: Dict) -> Dict:
    set_seed(int(cfg["seed"]))
    device = get_device()

    # ── data ────────────────────────────────────────────────────────
    (
        train_loader,
        embedding_loader,
        test_loader,
        split_indices,
        clean_labels,
        noisy_labels,
        is_noisy,
    ) = build_fewshot_loaders(
        dataset=cfg["dataset"],
        data_root=cfg["data_root"],
        shot=int(cfg["shot"]),
        seed=int(cfg["seed"]),
        num_classes=int(cfg["num_classes"]),
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        noise_ratio=float(cfg["noise_ratio"]),
    )

    n_train = len(clean_labels)
    total_epochs = int(cfg["epochs"])
    warmup_epochs = int(cfg.get("warmup_epochs", 5))
    bayes_mode = str(cfg.get("bayes_mode", "posterior_weight"))

    # ── init bookkeeping ────────────────────────────────────────────
    conflict_scores = np.zeros(n_train, dtype=np.float32)
    sample_weights = np.ones(n_train, dtype=np.float32)
    precision = recall = auc = float("nan")

    # Bayes-SCG specific bookkeeping.
    evidence_vectors: List = []
    posterior_results: List = []
    decision_results: List = []

    # ── embedding & conflict (SCG and Bayes both need this) ─────────
    if cfg["method"] in ("scg", "bayes"):
        features, emb_labels, _ = extract_embeddings(
            embedding_loader, device, pretrained=bool(cfg["pretrained_embeddings"])
        )
        conflict_scores = compute_conflict_score(
            features, emb_labels, k=int(cfg["k"]), metric="cosine"
        )

    # ── SCG: pre-compute weights ────────────────────────────────────
    if cfg["method"] == "scg":
        sample_weights = conflict_to_weight(
            conflict_scores,
            mode=cfg["governance"],
            lam=float(cfg["lam"]),
            w_min=float(cfg["w_min"]),
        )
        precision, recall, auc = noise_detection_metrics(conflict_scores, is_noisy)

    # ── build model ─────────────────────────────────────────────────
    model = build_model(
        cfg["model"], int(cfg["num_classes"]), pretrained=bool(cfg["model_pretrained"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    start = time.time()

    # ══════════════════════════════════════════════════════════════════
    # Bayes-SCG: warmup → evidence → posterior → weighted training
    # ══════════════════════════════════════════════════════════════════
    if cfg["method"] == "bayes":
        if warmup_epochs >= total_epochs:
            raise ValueError(
                f"warmup_epochs ({warmup_epochs}) must be < "
                f"total_epochs ({total_epochs}) for Bayes-SCG"
            )

        # Phase 1: warmup training + evidence collection.
        collector = EvidenceCollector(n_train, warmup_epochs)
        _warmup_epochs(
            model, train_loader, optimizer, device,
            warmup_epochs, collector, n_train,
        )

        # Phase 2: compute evidence vectors.
        evidence_vectors = collector.compute_evidence(conflict_scores)
        if not bool(cfg.get("use_stability_evidence", True)):
            evidence_vectors = [
                type(ev)(conflict=ev.conflict, loss=ev.loss, stability=0.5)
                for ev in evidence_vectors
            ]

        # Phase 3: Bayesian posterior inference.
        governor = BayesianGovernor(
            noise_ratio=float(cfg["noise_ratio"]),
            conflict_prior_alpha=float(cfg["conflict_prior_alpha"]),
            rare_boost_beta=float(cfg["rare_boost_beta"]),
            rare_conflict_threshold=float(cfg["rare_conflict_threshold"]),
            rare_stability_threshold=float(cfg["rare_stability_threshold"]),
            rare_loss_threshold=float(cfg["rare_loss_threshold"]),
        )
        posterior_results = governor.infer_posterior(evidence_vectors)

        # Phase 4: decision policy → sample weights.
        policy = DecisionPolicy(
            mode=bayes_mode,
            quarantine_threshold=float(cfg["quarantine_threshold"]),
            boundary_weight=float(cfg["bayes_boundary_weight"]),
        )
        decision_results = policy.decide_all(posterior_results)
        sample_weights = policy.get_weights(decision_results)

        # Noise detection from Bayesian P(noisy | E).
        p_noisy = np.array(
            [p.probs["noisy"] for p in posterior_results], dtype=np.float32
        )
        precision, recall, auc = noise_detection_metrics(p_noisy, is_noisy)

        # Phase 5: remaining epochs with Bayesian weights.
        weights_tensor = torch.tensor(sample_weights, dtype=torch.float32, device=device)
        remaining = total_epochs - warmup_epochs
        print(f"\nBayes-SCG: warmup done, {remaining} weighted epochs remain")
        _train_epochs(
            model, train_loader, optimizer, device,
            remaining, weights_tensor, "bayes", n_train,
            start_epoch=warmup_epochs,
            loss_config=cfg,
        )

    # ══════════════════════════════════════════════════════════════════
    # CE / SCG: standard training (all epochs, possibly weighted)
    # ══════════════════════════════════════════════════════════════════
    else:
        weights_tensor = torch.tensor(sample_weights, dtype=torch.float32, device=device)
        _train_epochs(
            model, train_loader, optimizer, device,
            total_epochs, weights_tensor, cfg["method"], n_train,
            loss_config=cfg,
        )

    train_time = time.time() - start
    metrics = evaluate(model, test_loader, device)

    # ── result ──────────────────────────────────────────────────────
    result = {
        "dataset": cfg["dataset"],
        "shot": cfg["shot"],
        "noise": cfg["noise_ratio"],
        "seed": cfg["seed"],
        "method": cfg["method"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time": round(train_time, 3),
        "gpu_memory": torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else 0,
        "noise_precision": precision,
        "noise_recall": recall,
        "noise_auc": auc,
    }

    summary_path = os.path.join(cfg["output_dir"], "tables", "metrics.csv")
    append_csv(summary_path, result, result.keys())

    # ── per-sample output ───────────────────────────────────────────
    if cfg["method"] == "bayes":
        sample_rows = _build_sample_rows_bayes(
            split_indices,
            clean_labels,
            noisy_labels,
            conflict_scores,
            evidence_vectors,
            posterior_results,
            decision_results,
            is_noisy,
        )
    elif cfg["method"] == "scg":
        sample_rows = _build_sample_rows_scg(
            split_indices,
            clean_labels,
            noisy_labels,
            conflict_scores,
            sample_weights,
            is_noisy,
        )
    else:
        sample_rows = _build_sample_rows_ce(
            split_indices, clean_labels, noisy_labels, is_noisy, sample_weights
        )

    sample_path = os.path.join(
        cfg["output_dir"],
        "tables",
        f"samples_{cfg['dataset']}_{cfg['shot']}shot_"
        f"noise{cfg['noise_ratio']}_seed{cfg['seed']}_{cfg['method']}.csv",
    )
    write_csv(sample_path, sample_rows, list(sample_rows[0].keys()))
    return result


def main() -> None:
    cfg = merged_config(parse_args())
    result = train_one(cfg)
    print(result)


if __name__ == "__main__":
    main()
