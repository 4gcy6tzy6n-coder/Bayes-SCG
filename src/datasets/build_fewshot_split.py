import argparse
import os
from typing import List

import numpy as np

from src.utils import write_json


def build_fewshot_indices(targets: List[int], shot: int, seed: int, num_classes: int) -> List[int]:
    rng = np.random.default_rng(seed)
    indices = []
    targets_array = np.asarray(targets)
    for cls in range(num_classes):
        cls_indices = np.flatnonzero(targets_array == cls)
        if len(cls_indices) < shot:
            raise ValueError(f"class {cls} has only {len(cls_indices)} samples, fewer than shot={shot}")
        chosen = rng.choice(cls_indices, size=shot, replace=False)
        indices.extend(chosen.tolist())
    rng.shuffle(indices)
    return [int(i) for i in indices]


def split_path(split_dir: str, dataset: str, shot: int, seed: int) -> str:
    return os.path.join(split_dir, f"{dataset}_{shot}shot_seed{seed}.json")


def save_fewshot_split(dataset: str, shot: int, seed: int, targets: List[int], num_classes: int, split_dir: str) -> str:
    indices = build_fewshot_indices(targets, shot, seed, num_classes)
    path = split_path(split_dir, dataset, shot, seed)
    write_json(path, {"dataset": dataset, "shot": shot, "seed": seed, "indices": indices})
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-dir", default="./data/splits")
    args = parser.parse_args()

    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except ImportError as exc:
        raise RuntimeError("torchvision is required for CIFAR split generation.") from exc

    cls = CIFAR10 if args.dataset == "cifar10" else CIFAR100
    train = cls(root=args.data_root, train=True, download=True)
    num_classes = 10 if args.dataset == "cifar10" else 100
    path = save_fewshot_split(args.dataset, args.shot, args.seed, train.targets, num_classes, args.split_dir)
    print(path)


if __name__ == "__main__":
    main()
