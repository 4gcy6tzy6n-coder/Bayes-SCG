import torch.nn as nn


def build_resnet18(num_classes: int = 10, pretrained: bool = False, feature_only: bool = False) -> nn.Module:
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError("torchvision is required for ResNet18.") from exc

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    if feature_only:
        model.fc = nn.Identity()
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
