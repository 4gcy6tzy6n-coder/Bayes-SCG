from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class NoiseResult:
    noisy_labels: List[int]
    is_noisy: List[bool]


def inject_symmetric_noise(labels: List[int], num_classes: int, noise_ratio: float, seed: int) -> NoiseResult:
    if noise_ratio <= 0:
        return NoiseResult(noisy_labels=list(labels), is_noisy=[False] * len(labels))
    if not 0 <= noise_ratio < 1:
        raise ValueError("noise_ratio must be in [0, 1)")

    rng = np.random.default_rng(seed)
    labels_array = np.asarray(labels, dtype=np.int64)
    n_noisy = int(round(len(labels_array) * noise_ratio))
    noisy_indices = rng.choice(len(labels_array), size=n_noisy, replace=False)
    noisy_labels = labels_array.copy()
    for idx in noisy_indices:
        current = int(labels_array[idx])
        candidates = [c for c in range(num_classes) if c != current]
        noisy_labels[idx] = int(rng.choice(candidates))

    is_noisy = np.zeros(len(labels_array), dtype=bool)
    is_noisy[noisy_indices] = True
    return NoiseResult(noisy_labels=noisy_labels.tolist(), is_noisy=is_noisy.tolist())
