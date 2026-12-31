"""Grad-CAM heatmaps for the interactive demo and evaluation grids."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import Config
from .data import IMAGENET_MEAN, IMAGENET_STD, build_transforms, load_metadata
from .model import load_classifier
from .utils import get_device


def _last_conv_layer(model, arch):
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith(("efficientnet", "mobilenet")):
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


def explain_image(cam: GradCAM, image: Image.Image, transform, device):
    """Use one forward pass for the heatmap, predicted class and full probability vector."""
    tensor = transform(image.convert("RGB"))
    heat, predicted, probabilities = cam(tensor.unsqueeze(0).to(device))
    base = _denorm(tensor)
    height, width = base.shape[:2]
    heatmap = Image.fromarray((heat[0] * 255).astype(np.uint8))
    resized = np.array(heatmap.resize((width, height))) / 255.0
    return base, resized, predicted[0], probabilities[0]


def run_gradcam(cfg: Config, n_samples: int = 8):
    device = get_device(cfg.device)
    out_dir = cfg.out_path()
    prefix = f"{cfg.task}_{cfg.run_name}"

    model, class_names, arch = load_classifier(out_dir / f"{prefix}_weights.pt", device)
    cam = GradCAM(model, _last_conv_layer(model, arch))
    _, eval_tf = build_transforms(cfg.img_size)

    df = load_metadata(cfg.data_root_path(), cfg.train_metadata)
    sample = df.sample(n=min(n_samples, len(df)), random_state=cfg.seed).reset_index(drop=True)

    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)

    for i, row in sample.iterrows():
        with Image.open(cfg.data_root_path() / row["image_path"]) as image:
            base, heat, pred, probs = explain_image(cam, image, eval_tf, device)
        axes[i].imshow(base)
        axes[i].imshow(heat, cmap="jet", alpha=0.45)
        pred_name = class_names[pred]
        conf = probs[pred]
        correct = pred == int(row["class_id"])
        color = "green" if correct else "red"
        axes[i].set_title(f"{pred_name} ({conf:.2f})", color=color, fontsize=9)
        axes[i].axis("off")

    for j in range(len(sample), len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{cfg.task} {arch} Grad-CAM (green=correct, red=wrong)")
    fig.tight_layout()
    path = out_dir / f"fig_{prefix}_gradcam.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved Grad-CAM grid -> {path}")
    return path
