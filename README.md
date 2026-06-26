# Animal & Bird Image Classification

Two end-to-end image classification systems built from scratch: a **coarse-grained
animal classifier** (10 everyday animals) and a harder **fine-grained bird-species
classifier** (10 visually similar species). Each task is taken from raw images all the
way to a deployable, explainable model, and benchmarked on a held-out Kaggle test set.

The project pairs a **classic machine-learning baseline** (hand-crafted features +
Logistic Regression / SVM / Random Forest / ensembles) with a **modern transfer-learning
pipeline** (fine-tuned ResNet50), so the two approaches can be compared directly on the
same data.

![Demo screenshot - bird](task2_test.png)

> Live demo: pick a model, upload an image, and get top-3 predictions with a Grad-CAM
> heatmap. Above, the bird classifier correctly favours *Herring Gull* over the very
> similar *Ring-billed Gull*, attending to the body and wings.

## Highlights

- **+37 pts accuracy** on the animal task by moving from hand-crafted features to a
  fine-tuned CNN (**0.57 → 0.94** validation accuracy).
- **Fine-grained recognition** of 10 bird species that are easy to confuse even for
  humans (two gull species, two yellow warblers), reaching **0.92** validation accuracy.
- **Model explainability** with Grad-CAM, showing the network attends to the animal /
  bird itself rather than the background.
- **Interactive demo**: upload an image and get top-3 predictions with a Grad-CAM
  heatmap, served with Gradio.
- **Reproducible, config-driven pipeline**: one command trains, predicts and explains a
  model; everything is seeded and saved.

## Results

Held-out validation accuracy (0R = majority-class baseline):

| Task | 0R baseline | Classic ML | Fine-tuned ResNet50 |
|------|-------------|------------|---------------------|
| Animals (10 classes) | 0.10 | 0.57 | **0.94** |
| Birds (10 species, fine-grained) | 0.10 | 0.88 | **0.92** |

### What the model learns

**Grad-CAM** heatmaps (red = most influential region for the prediction). The network
focuses on the animal / bird itself, not the background:

![Animal Grad-CAM](task1_artefacts/fig_task1_cnn_gradcam.png)
![Bird Grad-CAM](task2_artefacts/fig_task2_cnn_gradcam.png)

**Fine-grained confusion matrix (birds).** Most species are recognised perfectly, and the
only meaningful errors fall on genuinely ambiguous pairs — Herring Gull ↔ Ring-billed Gull
and Wilson's ↔ Yellow Warbler — which is exactly where a fine-grained classifier is
expected to struggle:

![Bird confusion matrix](task2_artefacts/fig_task2_cnn_confusion.png)

Training curves are saved alongside each model
(`task1_artefacts/fig_task1_cnn_training_curves.png`), showing the two-stage fine-tuning
schedule and the accuracy jump once the backbone is unfrozen.

## Approach

**Data.** ~3.7k animal images across 10 classes; ~0.4k bird images across 10 species.
Both come with metadata CSVs (`image_id`, `image_path`, `class_id`).

**Classic ML baseline.** Combines provided and hand-engineered features (colour
histograms, HOG-PCA, texture/shape descriptors), then trains Logistic Regression, an RBF
SVM, a Random Forest and a soft-voting ensemble with cross-validated grid search. Lives
in `task1.ipynb` / `task2.ipynb`.

**Transfer-learning pipeline (`imageclf/`).** Fine-tunes an ImageNet-pretrained ResNet50
on the raw images:

- Data augmentation: random resized crop, horizontal flip, colour jitter, rotation, mixup.
- Two-stage schedule: warm up the classifier head with the backbone frozen, then
  fine-tune the whole network with a low learning rate, cosine decay and early stopping.
- Label smoothing + AdamW; horizontal-flip test-time augmentation at inference.
- Auto-detects CUDA / Apple-Silicon MPS / CPU.

## Quickstart

```bash
pip install -r requirements.txt

make task1     # train + predict + Grad-CAM for the animal model
make task2     # train + predict + Grad-CAM for the bird model
make demo      # launch the interactive Gradio demo
```

Or call the CLI directly:

```bash
python -m imageclf.cli all --config configs/task1.yaml
python -m imageclf.cli train   --config configs/task2.yaml
python -m imageclf.cli predict --config configs/task2.yaml
python -m imageclf.cli gradcam --config configs/task2.yaml
```

Every run writes weights, a Kaggle-format submission, metrics, training curves, a
confusion matrix and a Grad-CAM grid into the matching `*_artefacts/` folder, prefixed
with `_cnn_`.

## Repository layout

```
imageclf/            # transfer-learning pipeline (data, model, training, predict, Grad-CAM, CLI)
configs/             # YAML experiment configs (one per task)
app.py               # Gradio demo (upload image -> top-3 + Grad-CAM)
task1.ipynb          # classic-ML baseline, animal task
task2.ipynb          # classic-ML baseline, bird task
task1_data/          # animal images + metadata + provided features
task2_data/          # bird images + metadata + provided features
task1_artefacts/     # submissions, metrics and figures (animals)
task2_artefacts/     # submissions, metrics and figures (birds)
requirements.txt
Makefile
```

## Demo

`app.py` launches a Gradio web app: pick a model (animals or birds), drop in an image,
and it returns the top-3 predicted classes with confidences plus a Grad-CAM overlay
showing where the model looked. Run it with `make demo`.

| Animals | Birds (fine-grained) |
|---------|----------------------|
| ![Animal demo](task1_test.png) | ![Bird demo](task2_test.png) |

## Tech stack

Python · PyTorch / torchvision · scikit-learn · NumPy / pandas · matplotlib · Gradio

## Authors

- **Francois Jundong Li**
- **Jizhu Yang**

## Notes

Runs are seeded for reproducibility. Trained weights are written to the `*_artefacts/`
folders; delete them to retrain from scratch. Results may vary slightly across hardware
and library versions.
