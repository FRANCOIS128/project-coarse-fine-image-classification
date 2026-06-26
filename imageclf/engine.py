"""Training / evaluation loops with mixup and two-stage fine-tuning."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .model import set_backbone_trainable


def _mixup(x, y, alpha, num_classes, device):
    """Return mixed inputs and soft (one-hot mixed) targets."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=device)
    mixed_x = lam * x + (1 - lam) * x[perm]
    y1 = nn.functional.one_hot(y, num_classes).float()
    y2 = nn.functional.one_hot(y[perm], num_classes).float()
    mixed_y = lam * y1 + (1 - lam) * y2
    return mixed_x, mixed_y


def _soft_ce(logits, soft_targets, label_smoothing=0.0):
    """Cross-entropy against soft targets, with optional label smoothing."""
    n = soft_targets.size(1)
    if label_smoothing > 0:
        soft_targets = soft_targets * (1 - label_smoothing) + label_smoothing / n
    log_probs = nn.functional.log_softmax(logits, dim=1)
    return -(soft_targets * log_probs).sum(dim=1).mean()


def train_one_epoch(model, loader, optimizer, device, num_classes, cfg):
    model.train()
    running_loss, seen = 0.0, 0
    hard_ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        if cfg.use_mixup:
            mixed_x, mixed_y = _mixup(x, y, cfg.mixup_alpha, num_classes, device)
            logits = model(mixed_x)
            loss = _soft_ce(logits, mixed_y, cfg.label_smoothing)
        else:
            logits = model(x)
            loss = hard_ce(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        seen += x.size(0)
    return running_loss / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return (accuracy, all_preds, all_targets)."""
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds.append(logits.argmax(1).cpu())
        targets.append(y)
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    acc = float((preds == targets).mean())
    return acc, preds, targets


def fit(model, train_loader, val_loader, device, num_classes, cfg, log=print):
    """Two-stage fine-tuning with early stopping. Returns (best_state, history)."""
    model.to(device)
    history = {"epoch": [], "phase": [], "train_loss": [], "val_acc": []}
    best_acc, best_state, epochs_no_improve = 0.0, copy.deepcopy(model.state_dict()), 0

    def run_phase(name, epochs, lr, trainable_backbone):
        nonlocal best_acc, best_state, epochs_no_improve
        set_backbone_trainable(model, cfg.arch, trainable_backbone)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        for ep in range(1, epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, device, num_classes, cfg)
            val_acc, _, _ = evaluate(model, val_loader, device)
            scheduler.step()
            history["epoch"].append(ep)
            history["phase"].append(name)
            history["train_loss"].append(train_loss)
            history["val_acc"].append(val_acc)
            flag = ""
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
                flag = "  <- best"
            else:
                epochs_no_improve += 1
            log(
                f"[{name}] epoch {ep:02d}/{epochs}  "
                f"loss={train_loss:.4f}  val_acc={val_acc:.4f}  "
                f"({time.time()-t0:.1f}s){flag}"
            )
            if trainable_backbone and epochs_no_improve >= cfg.early_stop_patience:
                log(f"Early stopping (no improvement for {cfg.early_stop_patience} epochs).")
                break

    log("Stage 1: training classifier head (backbone frozen)")
    run_phase("head", cfg.head_epochs, cfg.head_lr, trainable_backbone=False)
    log("Stage 2: fine-tuning full network")
    run_phase("finetune", cfg.finetune_epochs, cfg.finetune_lr, trainable_backbone=True)

    log(f"Best validation accuracy: {best_acc:.4f}")
    model.load_state_dict(best_state)
    return best_acc, history
