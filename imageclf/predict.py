"""Generate Kaggle-format submissions from a trained checkpoint."""

from __future__ import annotations

import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config
from .data import build_test_loader
from .model import load_classifier
from .utils import ensure_dir, get_device


@torch.no_grad()
def _predict_probs(model, loader, device, tta: bool):
    model.eval()
    all_ids, all_probs = [], []
    for x, ids in loader:
        x = x.to(device)
        logits = model(x)
        if tta:  # average with the horizontal flip
            logits = logits + model(torch.flip(x, dims=[3]))
        probs = F.softmax(logits, dim=1)
        all_probs.append(probs.cpu())
        all_ids.extend(list(ids))
    return all_ids, torch.cat(all_probs)


def predict(cfg: Config):
    device = get_device(cfg.device)
    out_dir = ensure_dir(cfg.out_path())
    prefix = f"{cfg.task}_{cfg.run_name}"

    model, _, _ = load_classifier(out_dir / f"{prefix}_weights.pt", device)
    loader = build_test_loader(cfg)
    ids, probs = _predict_probs(model, loader, device, cfg.tta)
    pred_ids = probs.argmax(1).numpy()

    submission = pd.DataFrame({"image_id": ids, "class_id": pred_ids})
    sub_path = out_dir / f"{prefix}_submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"Wrote {len(submission)} predictions -> {sub_path}")
    return sub_path
