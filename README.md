# Animal & Bird Image Classifier

Herring Gull or Ring-billed Gull? In this [bird prediction](task2_test.png), the model assigns the two species scores of 56% and 31%. The Grad-CAM overlay highlights a region near the wing.

**[View example](task2_test.png)** · [View Code](imageclf/) · [Run locally](#quickstart) · [Hugging Face Space](https://huggingface.co/spaces/Fran0008/animal-bird-classifier)

The hosted app may be asleep. The example below shows the three highest-scoring labels and the heatmap without requiring a running server.

![Gradio prediction for a flying gull with ranked species and a Grad-CAM overlay](task2_test.png)

## Results

This project began as a team study of image classification. It now includes two PyTorch models. One recognises ten animal categories and the other distinguishes ten bird species.

| Task | Model | Validation images | Validation accuracy |
|---|---|---:|---:|
| Animals | [Random forest](task1_artefacts/task1_results_summary.csv) | 750 | 56.8% |
| Animals | [Fine-tuned ResNet50](task1_artefacts/task1_cnn_metrics.csv) | 750 | 93.7% |
| Birds | [Fine-tuned ResNet50](task2_artefacts/task2_cnn_metrics.csv) | 84 | 91.7% |

The animal models used the same stratified validation split. Both neural networks report the best validation checkpoint. The test sets have no labels in this repository. The [bird voting ensemble](task2_artefacts/task2_results_summary.csv) scored 87.77% on out-of-fold predictions. That figure comes from a different evaluation protocol.

### Inspecting errors

Grad-CAM highlights regions associated with a particular class score. It can help identify images to inspect more closely. A heatmap alone cannot rule out background cues.

![Animal Grad-CAM](task1_artefacts/fig_task1_cnn_gradcam.png)
![Bird Grad-CAM](task2_artefacts/fig_task2_cnn_gradcam.png)

Use the bird confusion matrix to find which species the classifier mixes up. Compare it with the training curves for [animals](task1_artefacts/fig_task1_cnn_training_curves.png) and [birds](task2_artefacts/fig_task2_cnn_training_curves.png).

![Bird confusion matrix](task2_artefacts/fig_task2_cnn_confusion.png)

## Approach

The labelled data include 3,750 animal images and 417 bird images. Both tasks use metadata CSVs with image IDs, file paths and class labels.

The original notebooks compare logistic regression, an RBF support vector machine and a random forest using provided and engineered features. The bird notebook also evaluates a voting ensemble. See [the animal notebook](task1.ipynb) and [the bird notebook](task2.ipynb).

The [transfer learning pipeline](imageclf/) starts with ImageNet weights for ResNet50. It trains the classification head with the backbone frozen, then fine-tunes the entire network at a lower learning rate. Training uses random crops, flips, colour jitter, rotation and mixup, with AdamW, label smoothing, cosine decay and early stopping. Batch prediction supports horizontal-flip test-time augmentation. The code selects CUDA, Apple Silicon MPS or CPU at runtime.

## Quickstart

Train at least one model before launching the local app. The trained weights are generated locally. Training may download ImageNet weights on the first run.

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

A full task run saves the model weights, a Kaggle-format submission, validation metrics, training curves, a confusion matrix and a Grad-CAM grid in the matching `*_artefacts/` directory.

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

Run `make demo`, choose a trained model in Gradio and upload an image to see the top three predictions and a Grad-CAM overlay.

| Animals | Birds |
|---------|-------|
| ![Animal demo](task1_test.png) | ![Bird demo](task2_test.png) |

## Tech stack

Python · PyTorch / torchvision · scikit-learn · NumPy / pandas · matplotlib · Gradio

## Authors

- **Francois Jundong Li**
- **Jizhu Yang**

## Notes

The configurations specify the random seed. Results may vary with hardware and library versions.
