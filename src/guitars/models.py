from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

from .config import CLASSES, CNN_MEAN, CNN_STD, IMAGENET_MEAN, IMAGENET_STD, run_dir

PRETRAINED = {
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "vgg16": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}
BATCH_SIZE = {"base_cnn": 64, "mobilenet_v3_small": 64, "resnet18": 32, "vgg16": 8, "convnext_tiny": 8}


class BaseCNN(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES), widths: tuple[int, ...] = (32, 64, 128, 128)) -> None:
        super().__init__()
        layers = []
        channels = 3
        for width in widths:
            layers += [
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(channels, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images).mean(dim=(2, 3)))


def input_size(name: str) -> int:
    return 128 if name == "base_cnn" else 224


def normalization(name: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return (CNN_MEAN, CNN_STD) if name == "base_cnn" else (IMAGENET_MEAN, IMAGENET_STD)


def head_of(model: nn.Module) -> nn.Linear:
    if isinstance(model, BaseCNN):
        return model.head
    if isinstance(getattr(model, "fc", None), nn.Linear):
        return model.fc
    return model.classifier[-1]


def replace_head(model: nn.Module, num_classes: int) -> nn.Linear:
    head = nn.Linear(head_of(model).in_features, num_classes)
    if isinstance(getattr(model, "fc", None), nn.Linear):
        model.fc = head
    else:
        model.classifier[-1] = head
    return head


def create(name: str, pretrained: bool = True) -> nn.Module:
    if name == "base_cnn":
        return BaseCNN(len(CLASSES))
    build, weights = PRETRAINED[name]
    model = build(weights=weights if pretrained else None)
    replace_head(model, len(CLASSES))
    return model


def load(name: str, checkpoint: Path | None = None, device: str | torch.device = "cpu") -> nn.Module:
    model = create(name, pretrained=False)
    checkpoint = checkpoint or run_dir(name) / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()
