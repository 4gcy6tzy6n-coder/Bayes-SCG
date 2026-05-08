import numpy as np
import torch
from tqdm import tqdm

from src.models.resnet18 import build_resnet18


@torch.no_grad()
def extract_embeddings(loader, device, pretrained: bool = True):
    model = build_resnet18(num_classes=1000, pretrained=pretrained, feature_only=True).to(device)
    model.eval()
    features, labels, indices = [], [], []
    for images, batch_labels, batch_indices in tqdm(loader, desc="extract embeddings", leave=False):
        images = images.to(device)
        feats = model(images).detach().cpu().numpy()
        features.append(feats)
        labels.append(batch_labels.numpy())
        indices.append(batch_indices.numpy())
    return np.concatenate(features), np.concatenate(labels), np.concatenate(indices)
