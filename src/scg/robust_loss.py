import torch
import torch.nn.functional as F


def generalized_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, q: float = 0.7) -> torch.Tensor:
    """Generalized Cross Entropy for noisy-label robust training."""
    if q <= 0:
        raise ValueError("q must be positive for generalized cross entropy")
    probs = F.softmax(logits, dim=1)
    py = probs.gather(1, labels.view(-1, 1)).squeeze(1).clamp_min(1e-8)
    return ((1.0 - py.pow(q)) / q).mean()


def symmetric_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.1,
    beta: float = 1.0,
) -> torch.Tensor:
    """Symmetric Cross Entropy = alpha * CE + beta * reverse CE."""
    ce = F.cross_entropy(logits, labels)
    probs = F.softmax(logits, dim=1).clamp(1e-7, 1.0)
    one_hot = F.one_hot(labels, num_classes=logits.size(1)).float()
    label_dist = one_hot.clamp(1e-4, 1.0)
    reverse_ce = -(probs * torch.log(label_dist)).sum(dim=1).mean()
    return alpha * ce + beta * reverse_ce
