"""Pretrained CNN backbones with a fresh classifier head."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def _replace_head(model: nn.Module, arch: str, num_classes: int) -> nn.Module:
    """Swap the final classifier layer for ``num_classes`` outputs."""
    if arch.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif arch.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch.startswith("mobilenet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return model


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Instantiate a torchvision backbone with ImageNet weights."""
    weights = "DEFAULT" if pretrained else None
    factory = getattr(models, arch, None)
    if factory is None:
        raise ValueError(f"Unknown torchvision model: {arch}")
    model = factory(weights=weights)
    return _replace_head(model, arch, num_classes)


def load_classifier(path: str | Path, device: torch.device) -> tuple[nn.Module, list[str], str]:
    """Load the model, class order and architecture saved by train()."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    arch = checkpoint["arch"]
    classes = checkpoint["class_names"]
    model = build_model(arch, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), classes, arch


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Freeze/unfreeze the backbone while always keeping the head trainable."""
    for param in model.parameters():
        param.requires_grad = trainable

    if arch.startswith("resnet"):
        head = model.fc
    elif arch.startswith("efficientnet"):
        head = model.classifier[1]
    elif arch.startswith("mobilenet"):
        head = model.classifier[-1]
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    for param in head.parameters():
        param.requires_grad = True
