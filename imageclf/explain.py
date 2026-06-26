"""Grad-CAM visualisations for the fine-tuned CNN.

Produces a grid of (image, heatmap overlay) pairs showing which regions drive
each prediction. Great for the fine-grained bird task where the model should
focus on discriminative parts (head, wing, beak).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import Config
from .data import IMAGENET_MEAN, IMAGENET_STD, build_transforms, load_metadata
from .model import build_model
from .utils import get_device


def _last_conv_layer(model, arch):
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith("efficientnet"):
        return model.features[-1]
    if arch.startswith("mobilenet"):
        return model.features[-1]
    raise ValueError(f"Unsupported arch for Grad-CAM: {arch}")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.activations = out.detach()

    def _bwd(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(1)
        self.model.zero_grad()
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.cpu().numpy(), class_idx.cpu().numpy(), logits.softmax(1).detach().cpu().numpy()


def _denorm(t):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (t.cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def run_gradcam(cfg: Config, n_samples: int = 8):
    device = get_device(cfg.device)
    out_dir = cfg.out_path()
    prefix = f"{cfg.task}_{cfg.run_name}"

    ckpt = torch.load(out_dir / f"{prefix}_weights.pt", map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model = build_model(ckpt["arch"], len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    cam = GradCAM(model, _last_conv_layer(model, ckpt["arch"]))
    _, eval_tf = build_transforms(cfg.img_size)

    df = load_metadata(cfg.data_root_path(), cfg.train_metadata)
    sample = df.sample(n=min(n_samples, len(df)), random_state=cfg.seed).reset_index(drop=True)

    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)

    for i, row in sample.iterrows():
        img = Image.open(cfg.data_root_path() / row["image_path"]).convert("RGB")
        x = eval_tf(img).unsqueeze(0).to(device)
        heat, pred, probs = cam(x)
        heat = heat[0]
        base = _denorm(eval_tf(img))
        heat_resized = np.array(
            Image.fromarray((heat * 255).astype(np.uint8)).resize(
                (base.shape[1], base.shape[0])
            )
        ) / 255.0
        axes[i].imshow(base)
        axes[i].imshow(heat_resized, cmap="jet", alpha=0.45)
        pred_name = class_names[pred[0]]
        conf = probs[0, pred[0]]
        correct = pred[0] == int(row["class_id"])
        color = "green" if correct else "red"
        axes[i].set_title(f"{pred_name} ({conf:.2f})", color=color, fontsize=9)
        axes[i].axis("off")

    for j in range(len(sample), len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{cfg.task} {ckpt['arch']} Grad-CAM (green=correct, red=wrong)")
    fig.tight_layout()
    path = out_dir / f"fig_{prefix}_gradcam.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved Grad-CAM grid -> {path}")
    return path
