# COMP30027 Project 2 — Coarse-to-Fine-Grained Image Classification

This archive contains the code, predictions, engineered/deep feature caches and
result tables for both tasks.

## Contents

```
.
├── task1.ipynb                 # Task 1 — coarse-grained (10 animal classes, 64×64)
├── task2.ipynb                 # Task 2 — fine-grained (10 bird species, 128×128)
├── requirements.txt            # Python dependencies
├── task1_data/                 # Provided Task 1 data (metadata + feature CSVs + raw images)
├── task2_data/                 # Provided Task 2 data
├── task1_artefacts/            # Outputs produced by task1.ipynb
└── task2_artefacts/            # Outputs produced by task2.ipynb
```

## Environment

* Python 3.10 or later (tested with Python 3.13).
* Install dependencies with:

```bash
pip install -r requirements.txt
```

`torch` and `torchvision` are only needed for the Task 2 ResNet50 feature
extractor in Section 3.5 of `task2.ipynb`. If they are missing, the deep-feature
section logs a notice and the rest of the notebook still runs.

## How to reproduce

The notebooks are fully deterministic with `random_state = 42`. Run them in this
order, top to bottom:

1. `jupyter nbconvert --to notebook --execute task1.ipynb --inplace`
2. `jupyter nbconvert --to notebook --execute task2.ipynb --inplace`

(or open them in JupyterLab and run all cells).

Engineered and deep-feature vectors are cached as `.npz` files inside
`task1_artefacts/` and `task2_artefacts/`. Re-running with the caches in place
skips the slow feature extraction step.

## Where to find the results

| Item                                     | File                                                                          |
| :--------------------------------------- | :---------------------------------------------------------------------------- |
| Best-model Kaggle submission (Task 1)    | `task1_artefacts/task1_submission.csv`                                        |
| Per-model Kaggle submissions (Task 1)    | `task1_artefacts/task1_submission_{logreg,svm_rbf,random_forest}.csv`         |
| Best-model Kaggle submission (Task 2)    | `task2_artefacts/task2_submission.csv`                                        |
| Per-model Kaggle submissions (Task 2)    | `task2_artefacts/task2_submission_{logreg,svm_rbf,random_forest,voting}.csv`  |
| Cross-validation grid results            | `task{1,2}_artefacts/task{1,2}_cv_grid_results.csv`                           |
| Final summary (best per model)           | `task{1,2}_artefacts/task{1,2}_results_summary.csv`                           |
| Confusion-pair tables                    | `task{1,2}_artefacts/task{1,2}_top_confused_pairs.csv`                        |
| Report-quality figures (PNG)             | `task{1,2}_artefacts/fig_*.png`                                               |

## Models implemented

| Task | Algorithms                                                                              |
| :--- | :-------------------------------------------------------------------------------------- |
| 1    | 0R baseline, Logistic Regression, RBF-kernel SVM, Random Forest                         |
| 2    | 0R baseline, Logistic Regression, RBF-kernel SVM, Random Forest, soft-voting ensemble   |

All non-trivial models are tuned with 5-fold stratified cross-validation
(`GridSearchCV`) over both their main hyper-parameters and the choice of feature
subset. Task 1 uses an additional 20 % held-out validation fold for the final
confusion matrix and per-class metrics; Task 2 uses 5-fold out-of-fold
predictions on the whole labelled set (only 417 images).

## Feature representations

* **Provided** (both tasks): `color_histogram.csv` (96 dims, RGB), `hog_pca.csv`
  (100 dims, HOG + PCA), `additional_features.csv` (23 dims).
* **Engineered, Task 1** (69 dims): HSV histograms, 2×2 spatial RGB means,
  9-bin Sobel gradient orientation histogram.
* **Engineered, Task 2** (118 dims): HSV histograms, 3×3 spatial HSV grid, RGB
  and approximate Lab colour moments, centre-vs-surround RGB contrast, 4×4
  grayscale variance grid, gradient orientation histogram.
* **Deep, Task 2** (2048 dims): activations of the average-pooling layer of an
  ImageNet-pretrained ResNet50 (`IMAGENET1K_V2`), used as a frozen feature
  extractor with the standard ImageNet preprocessing. The model was not
  fine-tuned on either CIFAR-10 or CUB-200-2011, which the project
  specification explicitly permits.
