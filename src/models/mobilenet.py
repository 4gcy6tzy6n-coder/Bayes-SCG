import torch.nn as nn


def build_mobilenet_v2(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    try:
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    except ImportError as exc:
        raise RuntimeError("torchvision is required for MobileNetV2.") from exc

    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model
