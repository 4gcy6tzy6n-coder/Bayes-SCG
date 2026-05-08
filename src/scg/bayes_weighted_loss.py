"""
Bayes-weighted loss for Bayes-SCG.

A thin wrapper around weighted cross-entropy — kept as a separate module
so the Bayes-SCG training path is self-contained and clearly named.
"""

import torch
import torch.nn.functional as F


def bayes_weighted_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Per-sample weighted cross-entropy loss.

    Args:
        logits: [N, C] model output logits.
        labels: [N] ground-truth (possibly noisy) labels.
        weights: [N] per-sample weights from Bayesian decision policy.

    Returns:
        Scalar mean weighted loss.
    """
    loss_per_sample = F.cross_entropy(logits, labels, reduction="none")
    return (loss_per_sample * weights).mean()
