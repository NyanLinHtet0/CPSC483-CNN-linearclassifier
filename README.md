# Handwritten Digit Recognition Project

This project trains and compares multiple handwritten digit recognition models using a small CNN-based architecture. The main goal is to compare a normal CNN classifier against a CNN feature extractor with an SVM-style classifier head, while also testing different optimizer choices such as SGD, SGD with momentum, and Adam.

The project uses a 20x20 grayscale digit dataset stored in `.npz` files. The CNN learns feature maps from the image data, and those feature maps can also be reused as extracted features for the SVM-style model.

## Project Goals

- Train a CNN for handwritten digit recognition.
- Compare optimizer choices such as SGD, SGD with momentum, and Adam.
- Extract CNN feature maps and reuse them as features for an SVM-style classifier.
- Compare training loss, test loss, training accuracy, and test accuracy across runs.
- Save model results inside `training_runs/` so they can be evaluated later.
- Use drawing canvas demos to test real-world inference on hand-drawn digits.

## Project Structure

```text
project_root/
│
├── data_pipeline/
│   └── Code for loading, formatting, resizing, and preparing the dataset.
│
├── digit_canvas_torch_pytorch/
│   └── PyTorch drawing canvas demo files for the normal CNN model.
│
├── digit_canvas_torch_svm/
│   └── Drawing canvas demo files for the CNN feature extractor + SVM-style model.
│
├── model_evaluation_tools/
│   └── Tools for comparing training runs, finding best epochs, and rebuilding result tables.
│
├── torch_cnn_lib/
│   └── Main PyTorch CNN library code, model definitions, helper functions, and training logic.
│
├── training_runs/
│   └── Saved model runs, metrics, weights, losses, and evaluation results.
│
├── .gitignore
│   └── Files and folders ignored by Git.
│
├── draw_torch_svm.py
│   └── Demo script for drawing and testing the SVM-style model.
│
├── drawtorch.py
│   └── Demo script for drawing and testing the normal PyTorch CNN model.
│
├── feature_torch_svm_runner.py
│   └── Training script for the CNN feature extractor + SVM-style classifier.
│
├── Featuremaps_generator.pt
│   └── Saved PyTorch model used to generate feature maps.
│
├── pytorch_cnn.py
│   └── Main PyTorch CNN training script.
│
├── train_20x20_dataset_ysize=10.npz
│   └── Training dataset with 20x20 grayscale images and 10 output classes.
│
└── test_20x20_dataset_ysize=10.npz
    └── Testing dataset with 20x20 grayscale images and 10 output classes.
```

## Main Files

### `pytorch_cnn.py`

This is the main training file for the PyTorch CNN model. It is used to train the normal CNN classifier with different optimizer settings.

The model follows this general structure:

```text
20x20 input
→ Conv layers
→ ReLU
→ Max Pooling
→ Flatten
→ Dense layers
→ Softmax classification
```

This script is used for runs such as:

- CNN + MLP head with SGD
- CNN + MLP head with SGD and momentum
- CNN + MLP head with Adam

### `feature_torch_svm_runner.py`

This file trains the CNN feature extractor + SVM-style classifier. Instead of using the normal CNN classifier head, it uses extracted CNN features and trains a simpler classifier on top of them.

The goal of this run is to test whether the CNN feature maps are already strong enough for a simpler classification head.

### `drawtorch.py`

This file opens a drawing canvas where a user can draw a digit and test the normal PyTorch CNN model.

### `draw_torch_svm.py`

This file opens a drawing canvas for testing the SVM-style model. It uses CNN-extracted features before making a prediction.

### `model_evaluation_tools/`

This folder contains scripts for evaluating and comparing saved training runs. These tools can be used to find the best epoch, compare test accuracy, compare losses, and rebuild result tables for the report.

### `training_runs/`

This folder stores the output of training. Depending on the run, it may include:

- Saved model weights
- Per-epoch metrics
- Training loss
- Test loss
- Training accuracy
- Test accuracy
- Best epoch information

## Dataset

The project currently uses two `.npz` dataset files:

```text
train_20x20_dataset_ysize=10.npz
test_20x20_dataset_ysize=10.npz
```

These files contain 20x20 grayscale digit images with 10 possible output classes, representing digits 0 through 9.

The dataset is already preprocessed, so the training scripts can load the `.npz` files directly.

## How to Run

### 1. Install dependencies

A basic setup should include:

```bash
pip install numpy matplotlib pillow scikit-learn torch torchvision
```

If CUDA is available and PyTorch is installed with GPU support, the PyTorch model can use the GPU automatically depending on the training script.

### 2. Train the normal CNN model

```bash
python pytorch_cnn.py
```

Use this script for the normal CNN training runs, including SGD, SGD with momentum, and Adam experiments.

### 3. Train the CNN feature extractor + SVM-style model

```bash
python feature_torch_svm_runner.py
```

This trains the SVM-style classifier using CNN-generated feature maps.

### 4. Test the normal CNN with the drawing canvas

```bash
python drawtorch.py
```

### 5. Test the SVM-style model with the drawing canvas

```bash
python draw_torch_svm.py
```

### 6. Evaluate saved models

Evaluation scripts are stored in:

```text
model_evaluation_tools/
```

For example, if there is an evaluation script named `evaluate_models.py`, run:

```bash
python model_evaluation_tools/evaluate_models.py
```

The evaluation tools are mainly used to compare saved training runs and find the best model or best epoch.

## Model Variants Compared

The main model variants are:

| Run | Description |
|---|---|
| CNN + MLP head with SGD | Baseline model |
| CNN + SVM-style head | Uses CNN feature maps with a simpler classifier head |
| CNN + MLP head with SGD + momentum | Tests whether momentum improves convergence |
| CNN + MLP head with Adam | Tests whether an adaptive optimizer improves training speed |

## Notes

- The CNN architecture is kept mostly the same so optimizer comparisons are more fair.
- The SVM-style model depends on the quality of the CNN feature maps.
- The drawing canvas demos are useful because they test real-world inference, not just dataset accuracy.
- The `training_runs/` folder may become large because it stores model outputs and saved results.
- Large generated files, cache files, and old training outputs should usually be ignored by Git.

## Recommended Git Ignore

A useful `.gitignore` setup for this project would include:

```gitignore
__pycache__/
*.pyc
.ipynb_checkpoints/

training_runs/
*.pt
*.pth
*.npz

.DS_Store
Thumbs.db
```

If the dataset or trained models need to be submitted, remove the matching lines from `.gitignore` before committing.

## Summary

This project explores handwritten digit recognition using a CNN model and a CNN feature extractor with an SVM-style classifier. The main focus is not only getting high accuracy, but also comparing how different model heads and optimizer choices affect training speed, test accuracy, and real-world inference performance.
