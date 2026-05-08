import os
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.datasets.build_fewshot_split import save_fewshot_split, split_path
from src.datasets.flowers102 import (
    Flowers102Dataset,
    build_fewshot_indices_from_pool,
    load_flowers102_metadata,
)
from src.datasets.noise_injection import NoiseResult, inject_symmetric_noise
from src.utils import read_json, write_json


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, labels: Optional[List[int]] = None):
        self.dataset = dataset
        self.labels = labels

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        if self.labels is not None:
            label = self.labels[index]
        return image, int(label), index


def cifar_transforms(train: bool) -> Callable:
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("torchvision is required for CIFAR transforms.") from exc

    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([transforms.ToTensor(), normalize])


def imagenet_embedding_transforms() -> Callable:
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("torchvision is required for CIFAR transforms.") from exc

    return transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def flowers102_transforms(train: bool) -> Callable:
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("torchvision is required for Flowers-102 transforms.") from exc

    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])


def build_cifar_datasets(dataset: str, data_root: str, train_transform: Callable, test_transform: Callable):
    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except ImportError as exc:
        raise RuntimeError("torchvision is required for CIFAR datasets.") from exc
    cls = CIFAR10 if dataset == "cifar10" else CIFAR100
    train_full = cls(root=data_root, train=True, transform=train_transform, download=True)
    train_for_split = cls(root=data_root, train=True, transform=imagenet_embedding_transforms(), download=True)
    test = cls(root=data_root, train=False, transform=test_transform, download=True)
    return train_full, train_for_split, test


def build_flowers102_datasets(data_root: str, train_transform: Callable, eval_transform: Callable):
    labels, train_ids, val_ids, test_ids = load_flowers102_metadata(data_root)
    train_full = Flowers102Dataset(data_root, labels, transform=train_transform)
    train_for_embedding = Flowers102Dataset(data_root, labels, transform=eval_transform)
    test_full = Flowers102Dataset(data_root, labels, transform=eval_transform)
    fewshot_pool = train_ids + val_ids
    return train_full, train_for_embedding, test_full, labels, fewshot_pool, test_ids


def build_fewshot_loaders(
    dataset: str,
    data_root: str,
    shot: int,
    seed: int,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    noise_ratio: float = 0.0,
    split_dir: str = "./data/splits",
) -> Tuple[DataLoader, DataLoader, DataLoader, List[int], List[int], List[int], List[bool]]:
    path = split_path(split_dir, dataset, shot, seed)
    if dataset in {"cifar10", "cifar100"}:
        train_transform = cifar_transforms(train=True)
        eval_transform = cifar_transforms(train=False)
        train_full, train_for_embedding, test = build_cifar_datasets(
            dataset, data_root, train_transform, eval_transform
        )
        if not os.path.exists(path):
            save_fewshot_split(dataset, shot, seed, train_full.targets, num_classes, split_dir)
        indices = read_json(path)["indices"]
        clean_labels = [int(train_full.targets[i]) for i in indices]
        test_subset = test
    elif dataset == "flowers102":
        train_transform = flowers102_transforms(train=True)
        eval_transform = flowers102_transforms(train=False)
        train_full, train_for_embedding, test_full, labels, fewshot_pool, test_ids = build_flowers102_datasets(
            data_root, train_transform, eval_transform
        )
        if not os.path.exists(path):
            indices = build_fewshot_indices_from_pool(
                fewshot_pool, labels, shot, seed, num_classes
            )
            write_json(
                path,
                {
                    "dataset": dataset,
                    "shot": shot,
                    "seed": seed,
                    "pool": "train+val",
                    "indices": indices,
                },
            )
        else:
            indices = read_json(path)["indices"]
        clean_labels = [int(labels[i]) for i in indices]
        test_subset = Subset(test_full, test_ids)
    else:
        raise NotImplementedError(
            "Supported datasets are cifar10, cifar100, and flowers102."
        )

    noise: NoiseResult = inject_symmetric_noise(clean_labels, num_classes, noise_ratio, seed)

    train_subset = Subset(train_full, indices)
    embedding_subset = Subset(train_for_embedding, indices)
    train_dataset = IndexedDataset(train_subset, noise.noisy_labels)
    embedding_dataset = IndexedDataset(embedding_subset, noise.noisy_labels)
    test_dataset = IndexedDataset(test_subset)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    embedding_loader = DataLoader(embedding_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, embedding_loader, test_loader, indices, clean_labels, noise.noisy_labels, noise.is_noisy
