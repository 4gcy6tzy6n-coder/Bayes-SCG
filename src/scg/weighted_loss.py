import torch.nn.functional as F


def weighted_cross_entropy(logits, labels, weights):
    loss = F.cross_entropy(logits, labels, reduction="none")
    return (loss * weights).mean()
