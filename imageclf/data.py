"""Datasets, transforms and dataloaders built from the metadata CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ImageNet normalisation (matches the pretrained backbones).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageDataset(Dataset):
    """Loads images listed in a metadata dataframe.

    Each row must contain `image_path` (relative to ``data_root``) and, for
    training data, a `class_id` column.
    """

    def __init__(self, df: pd.DataFrame, data_root: Path, transform, has_labels: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(self.data_root / row["image_path"]).convert("RGB")
        img = self.transform(img)
        if self.has_labels:
            return img, int(row["class_id"])
        return img, row["image_id"]


def build_transforms(img_size: int):
    """Return (train_transform, eval_transform)."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def load_metadata(data_root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(data_root) / name)


def build_train_val_loaders(cfg):
    """Stratified train/val split and dataloaders for training."""
    data_root = cfg.data_root_path()
    df = load_metadata(data_root, cfg.train_metadata)
    class_names = (
        df.drop_duplicates("class_id").sort_values("class_id")["class_name"].tolist()
    )

    train_df, val_df = train_test_split(
        df,
        test_size=cfg.val_size,
        stratify=df["class_id"],
        random_state=cfg.seed,
    )

    train_tf, eval_tf = build_transforms(cfg.img_size)
    train_ds = ImageDataset(train_df, data_root, train_tf, has_labels=True)
    val_ds = ImageDataset(val_df, data_root, eval_tf, has_labels=True)

    common = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader, class_names


def build_test_loader(cfg):
    data_root = cfg.data_root_path()
    df = load_metadata(data_root, cfg.test_metadata)
    _, eval_tf = build_transforms(cfg.img_size)
    test_ds = ImageDataset(df, data_root, eval_tf, has_labels=False)
    loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=False,
    )
    return loader
