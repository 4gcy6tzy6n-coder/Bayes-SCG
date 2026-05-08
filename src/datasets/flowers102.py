import os
from typing import Callable, List, Sequence

from PIL import Image
from torch.utils.data import Dataset


def load_flowers102_metadata(root: str):
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("scipy is required to read Flowers-102 .mat metadata.") from exc

    labels_path = os.path.join(root, "imagelabels.mat")
    split_path = os.path.join(root, "setid.mat")
    jpg_dir = os.path.join(root, "jpg")
    if not os.path.exists(labels_path) or not os.path.exists(split_path) or not os.path.isdir(jpg_dir):
        raise FileNotFoundError(
            "Flowers-102 root must contain jpg/, imagelabels.mat, and setid.mat."
        )

    labels = (loadmat(labels_path)["labels"][0] - 1).astype(int).tolist()
    setid = loadmat(split_path)
    train_ids = (setid["trnid"][0] - 1).astype(int).tolist()
    val_ids = (setid["valid"][0] - 1).astype(int).tolist()
    test_ids = (setid["tstid"][0] - 1).astype(int).tolist()
    return labels, train_ids, val_ids, test_ids


class Flowers102Dataset(Dataset):
    def __init__(
        self,
        root: str,
        labels: Sequence[int],
        transform: Callable | None = None,
    ):
        self.root = root
        self.labels = [int(label) for label in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image_path = os.path.join(self.root, "jpg", f"image_{index + 1:05d}.jpg")
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(self.labels[index])


def build_fewshot_indices_from_pool(
    pool_indices: Sequence[int],
    labels: Sequence[int],
    shot: int,
    seed: int,
    num_classes: int,
) -> List[int]:
    import numpy as np

    rng = np.random.default_rng(seed)
    selected: List[int] = []
    labels_array = np.asarray(labels)
    pool_array = np.asarray(pool_indices, dtype=int)
    for cls in range(num_classes):
        cls_indices = pool_array[labels_array[pool_array] == cls]
        if len(cls_indices) == 0:
            raise ValueError(f"class {cls} has no Flowers-102 samples in the few-shot pool")
        chosen_count = min(shot, len(cls_indices))
        chosen = rng.choice(cls_indices, size=chosen_count, replace=False)
        selected.extend(chosen.astype(int).tolist())
    rng.shuffle(selected)
    return selected
