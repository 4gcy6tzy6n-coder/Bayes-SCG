from src.models.mlp import SmallCNN
from src.models.mobilenet import build_mobilenet_v2
from src.models.resnet18 import build_resnet18


def build_model(name: str, num_classes: int, pretrained: bool = False):
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    if name == "mobilenet_v2":
        return build_mobilenet_v2(num_classes=num_classes, pretrained=pretrained)
    if name == "small_cnn":
        return SmallCNN(num_classes=num_classes)
    raise ValueError(f"unknown model: {name}")
