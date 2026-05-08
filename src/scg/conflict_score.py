from typing import Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def compute_conflict_score(features, labels, k: int = 5, metric: str = "cosine", eps: float = 1e-12) -> np.ndarray:
    """
    features: [N, D]
    labels: [N]
    return: conflict_scores [N], approximately in [0, 1]
    """
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if features.ndim != 2:
        raise ValueError("features must be a 2D array")
    n = features.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float32)

    k_eff = min(int(k), n - 1)
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric)
    nbrs.fit(features)
    distances, indices = nbrs.kneighbors(features)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    if metric == "cosine":
        sims = 1.0 - distances
    else:
        sims = 1.0 / (1.0 + distances)
    sims = np.clip(sims, 0.0, None)

    neighbor_labels = labels[indices]
    different = neighbor_labels != labels[:, None]
    numerator = (different * sims).sum(axis=1)
    denominator = sims.sum(axis=1) + eps
    return np.clip(numerator / denominator, 0.0, 1.0).astype(np.float32)


def noise_detection_metrics(conflict_scores, is_noisy, threshold: float = 0.7) -> Tuple[float, float, float]:
    conflict_scores = np.asarray(conflict_scores)
    is_noisy = np.asarray(is_noisy).astype(bool)
    predicted = conflict_scores >= threshold
    tp = np.logical_and(predicted, is_noisy).sum()
    precision = float(tp / max(predicted.sum(), 1))
    recall = float(tp / max(is_noisy.sum(), 1))
    if len(np.unique(is_noisy)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(is_noisy.astype(int), conflict_scores))
    return precision, recall, auc
