"""ResNet backbone factory for wildfire tile classification.

ResNet-18 is the primary architecture: small enough to train several epochs on an 8GB-VRAM
laptop GPU in minutes, and transfer learning from ImageNet gives a strong low-/mid-level visual
feature prior (edges, texture, color) that's directly relevant to fire/smoke discrimination.
ResNet-50 is trained as the explicit architecture-comparison required by the project spec --
deeper residual features, ~3x the parameters -- to check whether the extra capacity is actually
worth the ~2-3x slower training/inference on this task (see docs/experiments.md for the result).
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_model(architecture: str = "resnet18", num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
    elif architecture == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
    else:
        raise ValueError(f"unsupported architecture: {architecture}")

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze every parameter except the final classification head -- used to warm up
    the new `fc` layer for a couple of epochs before fine-tuning the full backbone."""
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
