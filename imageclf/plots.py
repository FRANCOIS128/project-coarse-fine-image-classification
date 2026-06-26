"""Evaluation figures: training curves and confusion matrix."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_training_curves(history: dict, out_path: Path, title: str):
    epochs = list(range(1, len(history["val_acc"]) + 1))
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, history["train_loss"], "o-", color="tab:red", label="train loss")
    ax1.set_xlabel("training epoch (across both stages)")
    ax1.set_ylabel("train loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_acc"], "s-", color="tab:blue", label="val accuracy")
    ax2.set_ylabel("validation accuracy", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    # Mark the stage boundary.
    n_head = sum(1 for p in history["phase"] if p == "head")
    if 0 < n_head < len(epochs):
        ax1.axvline(n_head + 0.5, color="gray", linestyle="--", alpha=0.7)
        ax1.text(n_head + 0.5, ax1.get_ylim()[1], " fine-tune \u2192",
                 va="top", ha="left", color="gray", fontsize=9)

    plt.title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, out_path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)

    thresh = 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
