"""Train a CNN for one task end to end and save all artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from .config import Config
from .data import build_train_val_loaders
from .engine import evaluate, fit
from .model import build_model
from .plots import plot_confusion_matrix, plot_training_curves
from .utils import ensure_dir, get_device, set_seed


def train(cfg: Config):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out_dir = ensure_dir(cfg.out_path())
    prefix = f"{cfg.task}_{cfg.run_name}"
    print(f"Device: {device} | arch: {cfg.arch} | task: {cfg.task}")

    train_loader, val_loader, class_names = build_train_val_loaders(cfg)
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = build_model(cfg.arch, num_classes, cfg.pretrained)
    best_acc, history = fit(model, train_loader, val_loader, device, num_classes, cfg)

    # Final evaluation on the held-out validation set (best weights restored).
    val_acc, val_preds, val_targets = evaluate(model, val_loader, device)

    # Persist weights + metadata for inference.
    ckpt_path = out_dir / f"{prefix}_weights.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": cfg.arch,
            "class_names": class_names,
            "img_size": cfg.img_size,
            "config": cfg.to_dict(),
        },
        ckpt_path,
    )

    # Save metrics + history.
    (out_dir / f"{prefix}_history.json").write_text(json.dumps(history, indent=2))
    pd.DataFrame(
        [{"task": cfg.task, "arch": cfg.arch, "best_val_acc": round(best_acc, 4)}]
    ).to_csv(out_dir / f"{prefix}_metrics.csv", index=False)

    # Figures.
    plot_training_curves(
        history,
        out_dir / f"fig_{prefix}_training_curves.png",
        f"{cfg.task} {cfg.arch} training",
    )
    plot_confusion_matrix(
        val_targets,
        val_preds,
        class_names,
        out_dir / f"fig_{prefix}_confusion.png",
        f"{cfg.task} {cfg.arch} validation confusion matrix",
    )

    print(f"\nSaved weights -> {ckpt_path}")
    print(f"Best validation accuracy: {best_acc:.4f}")
    return best_acc
