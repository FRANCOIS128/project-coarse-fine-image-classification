# COMP30027 Project 2 - Code and Results

This folder contains the code and generated results for both parts of Project 2. The two main files to run are `task1.ipynb` and `task2.ipynb`. Each notebook is written to be run from top to bottom, and it saves its predictions, plots and summary tables into the matching artefact folder.

## What is in this submission

- `task1.ipynb` contains the full pipeline for Task 1, the coarse-grained animal classification task.
- `task2.ipynb` contains the full pipeline for Task 2, the fine-grained bird species classification task.
- `task1_data/` and `task2_data/` contain the metadata, provided feature files and image folders used by the notebooks.
- `task1_artefacts/` and `task2_artefacts/` contain the outputs produced by the notebooks, including Kaggle-format prediction files, result summaries and figures.
- `requirements.txt` lists the Python packages used by the notebooks.
- `final_report.docx` is the written report.

## How to set up the environment

The code was written in Python and can be run in Jupyter Notebook or JupyterLab. From this project folder, install the required packages with:

```bash
pip install -r requirements.txt
```

The Task 2 notebook can use ImageNet ResNet50 features through `torch` and `torchvision`. These packages are listed in `requirements.txt`. If they are not installed, the notebook still runs the hand-crafted feature path, but the strongest Task 2 results use the cached deep features already saved in `task2_artefacts/`.

## How to run Task 1

Open `task1.ipynb` and run all cells in order.

The notebook loads the provided Task 1 features, builds extra image-based features, trains three supervised models, compares them with a 0R baseline, and writes the final Kaggle prediction file. The models tested are Logistic Regression, SVM with an RBF kernel, and Random Forest.

The main Task 1 outputs are:

- `task1_artefacts/task1_submission.csv` - the final Kaggle-format prediction file.
- `task1_artefacts/task1_submission_logreg.csv` - predictions from Logistic Regression.
- `task1_artefacts/task1_submission_svm_rbf.csv` - predictions from the RBF SVM.
- `task1_artefacts/task1_submission_random_forest.csv` - predictions from Random Forest.
- `task1_artefacts/task1_results_summary.csv` - the compact accuracy summary.
- `task1_artefacts/task1_cv_grid_results.csv` - the full cross-validation grid-search results.
- `task1_artefacts/fig_task1_*.png` - figures used for the report, including class distribution, confusion matrices, per-class accuracy and misclassification examples.

The best Task 1 model in the saved summary is Random Forest using all provided features plus the engineered features. Its cross-validation accuracy is 0.561 and its held-out validation accuracy is 0.568.

## How to run Task 2

Open `task2.ipynb` and run all cells in order.

The notebook follows the same overall structure as Task 1, but the features and evaluation are adapted for the smaller fine-grained bird dataset. It uses the provided features, additional hand-crafted colour and texture features, and cached ImageNet ResNet50 features. It trains Logistic Regression, an RBF SVM, Random Forest, and a soft-voting ensemble.

The main Task 2 outputs are:

- `task2_artefacts/task2_submission.csv` - the final Kaggle-format prediction file.
- `task2_artefacts/task2_submission_logreg.csv` - predictions from Logistic Regression.
- `task2_artefacts/task2_submission_svm_rbf.csv` - predictions from the RBF SVM.
- `task2_artefacts/task2_submission_random_forest.csv` - predictions from Random Forest.
- `task2_artefacts/task2_submission_voting.csv` - predictions from the soft-voting ensemble.
- `task2_artefacts/task2_results_summary.csv` - the compact out-of-fold accuracy summary.
- `task2_artefacts/task2_cv_grid_results.csv` - the full cross-validation grid-search results.
- `task2_artefacts/fig_task2_*.png` - figures used for the report, including confusion matrices, per-class accuracy, similar species examples and misclassification examples.

The best Task 2 model in the saved summary is the soft-voting ensemble using all provided features plus deep features. Its out-of-fold accuracy is 0.8777.

## Where to find the final predictions

For marking or Kaggle upload, the two final prediction files are:

```text
task1_artefacts/task1_submission.csv
task2_artefacts/task2_submission.csv
```

Both files use the required Kaggle format with the columns `image_id` and `class_id`.

## Notes on reproducibility

The notebooks use fixed random seeds where randomness is involved, so re-running them should give the same results apart from small library or hardware differences. Some intermediate feature arrays are cached as `.npz` files in the artefact folders to avoid recomputing them every time.

If the notebooks are run from a clean copy of the project, keep the folder structure unchanged. The paths in the code assume that `task1.ipynb`, `task2.ipynb`, `task1_data/`, `task2_data/`, `task1_artefacts/` and `task2_artefacts/` are all in the same top-level project directory.
