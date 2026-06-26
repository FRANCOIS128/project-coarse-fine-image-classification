"""Interactive Gradio demo for the fine-tuned animal / bird classifiers.

Upload an image and the app returns the top-3 predicted classes with
confidences plus a Grad-CAM heatmap showing where the model is looking.

Run locally:    python app.py
Deploy:         push to a Hugging Face Space (SDK: gradio).
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from imageclf.data import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from imageclf.explain import GradCAM, _denorm, _last_conv_layer
from imageclf.model import build_model
from imageclf.utils import get_device

DEVICE = get_device("auto")
IMG_SIZE = 224

# (display name, checkpoint path)
MODEL_PATHS = {
    "Animals (Task 1)": "task1_artefacts/task1_cnn_weights.pt",
    "Birds (Task 2)": "task2_artefacts/task2_cnn_weights.pt",
}


def _load(path: str):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    cam = GradCAM(model, _last_conv_layer(model, ckpt["arch"]))
    return {"model": model, "cam": cam, "classes": ckpt["class_names"], "arch": ckpt["arch"]}


# Lazily load whatever checkpoints exist.
LOADED = {name: _load(p) for name, p in MODEL_PATHS.items() if Path(p).exists()}
_, EVAL_TF = build_transforms(IMG_SIZE)


def predict(image: Image.Image, model_name: str):
    if image is None:
        return {}, None
    bundle = LOADED[model_name]
    x = EVAL_TF(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    # Grad-CAM also returns probabilities for the top class; recompute full probs.
    heat, _, _ = bundle["cam"](x)
    with torch.no_grad():
        probs = bundle["model"](x).softmax(1)[0].cpu().numpy()

    classes = bundle["classes"]
    confidences = {classes[i].replace("_", " "): float(probs[i]) for i in range(len(classes))}

    base = _denorm(EVAL_TF(image.convert("RGB")))
    heat = heat[0]
    heat_img = np.array(
        Image.fromarray((heat * 255).astype(np.uint8)).resize((base.shape[1], base.shape[0]))
    ) / 255.0
    overlay = (0.55 * base + 0.45 * _jet(heat_img)).clip(0, 1)
    return confidences, (overlay * 255).astype(np.uint8)


def _jet(gray):
    """Minimal jet-like colormap without importing matplotlib at runtime."""
    import matplotlib.cm as cm
    return cm.jet(gray)[..., :3]


def build_ui():
    choices = list(LOADED.keys())
    default = choices[0] if choices else None
    with gr.Blocks(title="Animal & Bird Classifier") as demo:
        gr.Markdown(
            "# Fine-Grained Animal & Bird Image Classifier\n"
            "Transfer-learned CNN (ResNet50) with data augmentation. "
            "Upload an image to see the top predictions and a Grad-CAM heatmap "
            "of where the model focuses."
        )
        if not choices:
            gr.Markdown(
                "**No trained weights found.** Run `make task1` / `make task2` first."
            )
            return demo
        with gr.Row():
            with gr.Column():
                model_name = gr.Dropdown(choices, value=default, label="Model")
                inp = gr.Image(type="pil", label="Input image")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Top predictions")
                cam_out = gr.Image(label="Grad-CAM (where the model looks)")
        btn.click(predict, inputs=[inp, model_name], outputs=[label, cam_out])
    return demo


if __name__ == "__main__":
    build_ui().launch()
