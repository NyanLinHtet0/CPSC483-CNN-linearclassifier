"""
feature_torch_svm_runner.py

PyTorch-only replacement for the sklearn SVM version.

Goal:
1. Load your trained CNN checkpoint.
2. Freeze the CNN convolution feature-map generator.
3. Extract final conv feature maps.
4. Flatten + standardize those features.
5. Train a GPU-friendly linear SVM-style classifier using nn.MultiMarginLoss.

This avoids sklearn LinearSVC, so training can run on CUDA.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from torch_cnn_lib import CNNConfig, SameArchitectureCNN, make_loaders
from torch_cnn_lib.paths import build_dataset_path


# -----------------------------
# Main experiment settings
# -----------------------------

OUTPUT_CLASSES = 10
IMAGE_INPUTSIZE = (20, 20)
KERNEL_SHAPE = (3, 3)
POOL_SIZE = (2, 2)
STRIDE = (2, 2)

WIDTHS = [32, 64]
HIDDEN_LAYERWIDTHS = [128, 64]

CHECKPOINT_PATH = "Featuremaps_generator.pt"

DATA_ROOT = "."
RESULTS_DIR = "training_runs"

BATCH_SIZE = 1024
SEED = 3

# SVM-style classifier settings
SVM_EPOCHS = 200
SVM_LR = 0.01
SVM_WEIGHT_DECAY = 1e-4
SVM_MARGIN = 1.0

# If your GPU runs out of memory, set this to "cpu".
# For your expected feature shape, CUDA should usually be fine.
FEATURE_STORAGE_DEVICE = "cuda"

# Saves the SVM head weights after every epoch.
SAVE_WEIGHTS_PER_EPOCH = True


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def build_cnn_config() -> CNNConfig:
    return CNNConfig(
        output_classes=OUTPUT_CLASSES,
        image_inputsize=IMAGE_INPUTSIZE,
        kernel_shape=KERNEL_SHAPE,
        pool_size=POOL_SIZE,
        stride=STRIDE,
        widths=WIDTHS,
        hidden_layerwidths=HIDDEN_LAYERWIDTHS,
        pad=1,
    )


def build_model(cnn_config: CNNConfig, device: torch.device) -> SameArchitectureCNN:
    model = SameArchitectureCNN(
        image_inputsize=cnn_config.image_inputsize,
        kernel_shape=cnn_config.kernel_shape,
        widths=cnn_config.widths,
        pool_size=cnn_config.pool_size,
        stride=cnn_config.stride,
        output_classes=cnn_config.output_classes,
        hidden_layerwidths=cnn_config.hidden_layerwidths,
        pad=cnn_config.pad,
    ).to(device)

    return model


def load_checkpoint_into_model(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    # Supports both raw state_dict and wrapped checkpoint formats.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint, strict=True)
    print(f"Loaded CNN checkpoint: {checkpoint_path}")


def freeze_conv_feature_generator(model: SameArchitectureCNN) -> None:
    for parameter in model.conv_stages.parameters():
        parameter.requires_grad = False

    model.conv_stages.eval()


@torch.no_grad()
def extract_flattened_conv_features(
    model: SameArchitectureCNN,
    loader,
    compute_device: torch.device,
    storage_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts features from:
        conv_stages -> flatten

    It does NOT use the dense_stack.
    """
    model.eval()

    all_features = []
    all_labels = []

    for images, labels in loader:
        images = images.to(compute_device, non_blocking=True)

        if images.ndim == 3:
            images = images.unsqueeze(1)

        x = images

        for stage in model.conv_stages:
            x = stage(x)

        x = torch.flatten(x, start_dim=1)

        all_features.append(x.to(storage_device))
        all_labels.append(labels.to(storage_device))

    X = torch.cat(all_features, dim=0).float()
    y = torch.cat(all_labels, dim=0).long()

    return X, y


def standardize_features(
    X_train: torch.Tensor,
    X_test: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU version of StandardScaler:
        X_scaled = (X - train_mean) / train_std

    Only train data is used to compute mean/std.
    """
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp_min(eps)

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std


class LinearSVMHead(nn.Module):
    """
    A linear classifier trained with hinge-style MultiMarginLoss.

    This is not sklearn's exact LinearSVC solver, but it is the PyTorch version
    of the same basic idea:
        frozen CNN features -> linear scores -> margin loss
    """

    def __init__(self, input_features: int, output_classes: int):
        super().__init__()
        self.linear = nn.Linear(input_features, output_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def iterate_feature_batches(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool,
):
    num_samples = X.shape[0]

    if shuffle:
        indices = torch.randperm(num_samples, device=X.device)
    else:
        indices = torch.arange(num_samples, device=X.device)

    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start:start + batch_size]
        yield X[batch_indices], y[batch_indices]


@torch.no_grad()
def evaluate_head(
    head: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    num_classes: int,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    head.eval()

    total_correct = 0
    total_samples = 0
    total_loss = 0.0

    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device=X.device)

    for batch_X, batch_y in iterate_feature_batches(X, y, batch_size=batch_size, shuffle=False):
        scores = head(batch_X)
        predictions = torch.argmax(scores, dim=1)

        batch_size_actual = batch_y.numel()

        if criterion is not None:
            batch_loss = criterion(scores, batch_y)
            total_loss += float(batch_loss.detach().cpu()) * batch_size_actual

        total_correct += int((predictions == batch_y).sum().item())
        total_samples += int(batch_size_actual)

        for true_label, pred_label in zip(batch_y, predictions):
            confusion[int(true_label), int(pred_label)] += 1

    accuracy = total_correct / max(total_samples, 1)

    results = {
        "accuracy": float(accuracy),
        "correct": int(total_correct),
        "samples": int(total_samples),
        "confusion_matrix": confusion.cpu().numpy(),
    }

    if criterion is not None:
        results["loss"] = float(total_loss / max(total_samples, 1))

    return results


def train_torch_linear_svm(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    device: torch.device,
    epoch_save_dir: str | Path | None = None,
    epoch_checkpoint_extra: dict[str, Any] | None = None,
) -> tuple[LinearSVMHead, dict[str, Any]]:
    input_features = int(X_train.shape[1])

    head = LinearSVMHead(
        input_features=input_features,
        output_classes=num_classes,
    ).to(device)

    # MultiMarginLoss is PyTorch's built-in multiclass hinge-style loss.
    criterion = nn.MultiMarginLoss(
        p=1,
        margin=SVM_MARGIN,
        reduction="mean",
    )

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=SVM_LR,
        weight_decay=SVM_WEIGHT_DECAY,
    )

    history = {
        "train_loss": [],
        "test_loss": [],
        "train_accuracy": [],
        "test_accuracy": [],
    }

    if epoch_save_dir is not None:
        epoch_save_dir = Path(epoch_save_dir)
        epoch_save_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    for epoch in range(1, SVM_EPOCHS + 1):
        head.train()

        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in iterate_feature_batches(
            X_train,
            y_train,
            batch_size=BATCH_SIZE,
            shuffle=True,
        ):
            optimizer.zero_grad(set_to_none=True)

            scores = head(batch_X)
            loss = criterion(scores, batch_y)

            loss.backward()
            optimizer.step()

            batch_size = batch_y.numel()
            total_loss += float(loss.detach().cpu()) * batch_size
            total_samples += int(batch_size)

        epoch_loss = total_loss / max(total_samples, 1)

        train_eval = evaluate_head(
            head=head,
            X=X_train,
            y=y_train,
            batch_size=BATCH_SIZE,
            num_classes=num_classes,
            criterion=criterion,
        )
        test_eval = evaluate_head(
            head=head,
            X=X_test,
            y=y_test,
            batch_size=BATCH_SIZE,
            num_classes=num_classes,
            criterion=criterion,
        )

        test_loss = float(test_eval["loss"])

        history["train_loss"].append(float(epoch_loss))
        history["test_loss"].append(test_loss)
        history["train_accuracy"].append(float(train_eval["accuracy"]))
        history["test_accuracy"].append(float(test_eval["accuracy"]))

        if SAVE_WEIGHTS_PER_EPOCH and epoch_save_dir is not None:
            epoch_checkpoint = {
                "epoch": int(epoch),
                "svm_head_state_dict": head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": float(epoch_loss),
                "test_loss": test_loss,
                "train_accuracy": float(train_eval["accuracy"]),
                "test_accuracy": float(test_eval["accuracy"]),
                "input_features": int(input_features),
                "num_classes": int(num_classes),
            }

            if epoch_checkpoint_extra is not None:
                epoch_checkpoint.update(epoch_checkpoint_extra)

            torch.save(
                epoch_checkpoint,
                epoch_save_dir / f"torch_svm_head_epoch_{epoch:03d}.pt",
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == SVM_EPOCHS:
            print(
                f"Epoch {epoch:03d}/{SVM_EPOCHS} | "
                f"Train Loss: {epoch_loss:.4f} | "
                f"Test Loss: {test_loss:.4f} | "
                f"Train Acc: {train_eval['accuracy']:.4%} | "
                f"Test Acc: {test_eval['accuracy']:.4%}"
            )

    train_time = time.perf_counter() - start_time

    final_train_eval = evaluate_head(
        head=head,
        X=X_train,
        y=y_train,
        batch_size=BATCH_SIZE,
        num_classes=num_classes,
        criterion=criterion,
    )
    final_test_eval = evaluate_head(
        head=head,
        X=X_test,
        y=y_test,
        batch_size=BATCH_SIZE,
        num_classes=num_classes,
        criterion=criterion,
    )

    metrics = {
        "classifier_type": "PyTorch Linear head + nn.MultiMarginLoss",
        "feature_source": "Frozen CNN conv_stages",
        "input_features": int(input_features),
        "num_classes": int(num_classes),
        "epochs": int(SVM_EPOCHS),
        "learning_rate": float(SVM_LR),
        "weight_decay": float(SVM_WEIGHT_DECAY),
        "margin": float(SVM_MARGIN),
        "batch_size": int(BATCH_SIZE),
        "train_time_seconds": float(train_time),
        "train_accuracy": float(final_train_eval["accuracy"]),
        "test_accuracy": float(final_test_eval["accuracy"]),
        "final_train_loss": float(final_train_eval["loss"]),
        "final_test_loss": float(final_test_eval["loss"]),
        "test_correct": int(final_test_eval["correct"]),
        "test_samples": int(final_test_eval["samples"]),
        "confusion_matrix": final_test_eval["confusion_matrix"],
        "history": history,
    }

    return head, metrics


def main():
    seed_everything(SEED)

    cnn_config = build_cnn_config()
    compute_device = get_device()

    if FEATURE_STORAGE_DEVICE == "cuda" and torch.cuda.is_available():
        feature_device = torch.device("cuda")
    else:
        feature_device = torch.device("cpu")

    print(f"CNN compute device: {compute_device}")
    print(f"Feature/classifier device: {feature_device}")

    model = build_model(cnn_config, compute_device)
    load_checkpoint_into_model(model, CHECKPOINT_PATH, compute_device)
    freeze_conv_feature_generator(model)

    train_path = build_dataset_path(
        split="train",
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        root=DATA_ROOT,
    )
    test_path = build_dataset_path(
        split="test",
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        root=DATA_ROOT,
    )

    train_loader, test_loader, num_classes = make_loaders(
        train_path=train_path,
        test_path=test_path,
        batch_size=BATCH_SIZE,
        device=compute_device,
        num_workers=0,
    )

    print("Extracting train CNN feature maps...")
    X_train, y_train = extract_flattened_conv_features(
        model=model,
        loader=train_loader,
        compute_device=compute_device,
        storage_device=feature_device,
    )

    print("Extracting test CNN feature maps...")
    X_test, y_test = extract_flattened_conv_features(
        model=model,
        loader=test_loader,
        compute_device=compute_device,
        storage_device=feature_device,
    )

    print(f"Raw train feature shape: {tuple(X_train.shape)}")
    print(f"Raw test feature shape:  {tuple(X_test.shape)}")

    print("Standardizing features...")
    X_train, X_test, feature_mean, feature_std = standardize_features(X_train, X_test)

    checkpoint_stem = Path(CHECKPOINT_PATH).stem
    output_dir = Path(RESULTS_DIR) / f"torch_svm_from_{checkpoint_stem}"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "output_classes": OUTPUT_CLASSES,
        "image_inputsize": IMAGE_INPUTSIZE,
        "kernel_shape": KERNEL_SHAPE,
        "pool_size": POOL_SIZE,
        "stride": STRIDE,
        "widths": WIDTHS,
        "hidden_layerwidths": HIDDEN_LAYERWIDTHS,
        "checkpoint_path": CHECKPOINT_PATH,
    }

    epoch_save_dir = output_dir / "epoch_weights"

    print("Training PyTorch SVM-style head...")
    svm_head, metrics = train_torch_linear_svm(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=num_classes,
        device=feature_device,
        epoch_save_dir=epoch_save_dir,
        epoch_checkpoint_extra={
            "feature_mean": feature_mean.detach().cpu(),
            "feature_std": feature_std.detach().cpu(),
            "config": config,
        },
    )

    torch.save(
        {
            "svm_head_state_dict": svm_head.state_dict(),
            "feature_mean": feature_mean.detach().cpu(),
            "feature_std": feature_std.detach().cpu(),
            "config": config,
            "metrics": json_safe(metrics),
        },
        output_dir / "torch_svm_head.pt",
    )

    with open(output_dir / "torch_svm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(metrics), f, indent=2)

    print("\nFinal PyTorch SVM-style Results")
    print(f"Train Accuracy: {metrics['train_accuracy']:.4%}")
    print(f"Test Accuracy:  {metrics['test_accuracy']:.4%}")
    print(f"Final Test Loss: {metrics['final_test_loss']:.4f}")
    print(f"Correct: {metrics['test_correct']}/{metrics['test_samples']}")
    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print(f"\nSaved outputs to: {output_dir}")
    print(f"Saved per-epoch SVM weights to: {epoch_save_dir}")


if __name__ == "__main__":
    main()
