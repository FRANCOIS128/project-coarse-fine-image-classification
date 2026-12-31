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
from PIL import Image

from imageclf.data import build_transforms
from imageclf.explain import GradCAM, _last_conv_layer, explain_image
from imageclf.model import load_classifier
from imageclf.utils import get_device

DEVICE = get_device("auto")
IMG_SIZE = 224

# (display name, checkpoint path)
MODEL_PATHS = {
    "Animals (Task 1)": "task1_artefacts/task1_cnn_weights.pt",
    "Birds (Task 2)": "task2_artefacts/task2_cnn_weights.pt",
}


def _load(path: str):
    model, classes, arch = load_classifier(path, DEVICE)
    cam = GradCAM(model, _last_conv_layer(model, arch))
    return {"model": model, "cam": cam, "classes": classes, "arch": arch}


LOADED = {name: _load(p) for name, p in MODEL_PATHS.items() if Path(p).exists()}
_, EVAL_TF = build_transforms(IMG_SIZE)


def predict(image: Image.Image, model_name: str):
    if image is None:
        return {}, None
    bundle = LOADED[model_name]
    base, heat, _, probs = explain_image(bundle["cam"], image, EVAL_TF, DEVICE)
    confidences = {
        name.replace("_", " "): float(probs[i])
        for i, name in enumerate(bundle["classes"])
    }
    overlay = (0.55 * base + 0.45 * _jet(heat)).clip(0, 1)
    return confidences, (overlay * 255).astype(np.uint8)


def _jet(gray):
    from matplotlib import cm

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
