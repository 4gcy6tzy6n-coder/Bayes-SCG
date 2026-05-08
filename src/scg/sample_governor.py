import numpy as np


def conflict_to_weight(
    conflict_scores,
    mode: str = "soft",
    lam: float = 0.5,
    w_min: float = 0.2,
    clean_threshold: float = 0.3,
    quarantine_threshold: float = 0.7,
):
    """
    Convert conflict score to training weight.
    Supports: soft, three_zone, hard_filter.
    """
    scores = np.asarray(conflict_scores, dtype=np.float32)
    if mode == "soft":
        weights = 1.0 - lam * scores
        return np.maximum(weights, w_min).astype(np.float32)
    if mode == "three_zone":
        weights = np.ones_like(scores, dtype=np.float32)
        weights[(scores >= clean_threshold) & (scores < quarantine_threshold)] = 0.5
        weights[scores >= quarantine_threshold] = w_min
        return weights
    if mode == "hard_filter":
        weights = np.ones_like(scores, dtype=np.float32)
        weights[scores >= quarantine_threshold] = 0.0
        return weights
    raise ValueError(f"unknown governance mode: {mode}")
