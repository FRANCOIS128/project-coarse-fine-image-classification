"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml


@dataclass
class Config:
    # Identification
    task: str = "task1"                      # used for naming outputs
    data_root: str = "task1_data"            # folder holding images/ + metadata
    train_metadata: str = "train_metadata.csv"
    test_metadata: str = "test_metadata.csv"
    out_dir: str = "task1_artefacts"         # where to save weights/figures
    run_name: str = "cnn"

    # Model
    arch: str = "resnet50"                   # torchvision model name
    pretrained: bool = True
    img_size: int = 224

    # Data / split
    val_size: float = 0.2
    num_workers: int = 4
    batch_size: int = 32

    # Two-stage fine-tuning
    head_epochs: int = 3                     # train only the classifier head
    finetune_epochs: int = 15                # then unfreeze the whole network
    head_lr: float = 1e-3
    finetune_lr: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    early_stop_patience: int = 5

    # Augmentation
    use_mixup: bool = True
    mixup_alpha: float = 0.2

    # Inference
    tta: bool = True                         # horizontal-flip test-time aug

    # Misc
    seed: int = 42
    device: str = "auto"

    def data_root_path(self) -> Path:
        return Path(self.data_root)

    def out_path(self) -> Path:
        return Path(self.out_dir)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
