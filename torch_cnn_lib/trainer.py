from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import CNNConfig, TrainConfig
from .data import make_loaders
from .metrics import EvaluationResult, build_confusion_matrix, compute_per_class_accuracy
from .model import SameArchitectureCNN
from .numpy_weights import load_numpy_weights_into_pytorch
from .paths import (
    build_dataset_path,
    build_epoch_weight_path,
    build_weight_path,
    prepare_pytorch_run_paths,
)
from .plots import plot_confusion_matrix, plot_loss_curves


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_optimizer(model: nn.Module, train_config: TrainConfig):
    optimizer_name = train_config.optimizer_name.lower()

    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=train_config.learning_rate,
            momentum=train_config.momentum,
            weight_decay=train_config.weight_decay,
        )

    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )

    raise ValueError(
        f"Unknown optimizer_name: {train_config.optimizer_name}. "
        "Use 'sgd' or 'adam'."
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_metrics_json(metrics_path: str | Path | None, metrics: dict[str, Any]) -> None:
    if metrics_path is None:
        return

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = metrics_path.with_suffix(metrics_path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(metrics), f, indent=2)

    os.replace(temp_path, metrics_path)


def save_pytorch_weights(
    model: nn.Module,
    output_dir: str | Path,
    file_stem: str,
    epoch_number: int | None = None,
    is_initial: bool = False,
    verbose: bool = True,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = build_epoch_weight_path(
        output_dir=output_dir,
        file_stem=file_stem,
        epoch_number=epoch_number,
        is_initial=is_initial,
    )
    torch.save(model.state_dict(), path)

    if verbose:
        print(f"Saved PyTorch weights: {path}")

    return path


def train_one_epoch_with_batches(
    model: nn.Module,
    train_loader,
    criterion,
    optimizer,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[float, list[float], int, int, float]:
    model.train()

    total_loss = 0.0
    total_samples = 0
    num_correct = 0
    batch_loss_history: list[float] = []

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)

        # Record training accuracy from this batch before the optimizer update.
        predictions = torch.argmax(logits.detach(), dim=1)
        num_correct += int((predictions == labels).sum().item())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        batch_loss = float(loss.detach().cpu())
        total_loss += batch_loss * batch_size
        total_samples += batch_size
        batch_loss_history.append(batch_loss)

    epoch_loss = total_loss / max(total_samples, 1)
    epoch_accuracy = num_correct / max(total_samples, 1)
    return epoch_loss, batch_loss_history, total_samples, num_correct, epoch_accuracy


def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion,
    optimizer,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Compatibility wrapper: returns only the average epoch loss."""
    epoch_loss, _, _, _, _ = train_one_epoch_with_batches(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        use_amp=use_amp,
    )
    return epoch_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader,
    criterion,
    device: torch.device,
    num_classes: int,
    verbose: bool = False,
    prefix: str = "Test",
) -> EvaluationResult:
    model.eval()

    total_loss = 0.0
    total_samples = 0
    num_correct = 0

    all_predictions = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        predictions = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        num_correct += int((predictions == labels).sum().item())

        all_predictions.append(predictions.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_predictions = np.concatenate(all_predictions)
    all_labels = np.concatenate(all_labels)

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = num_correct / max(total_samples, 1)
    conf_matrix = build_confusion_matrix(all_labels, all_predictions, num_classes)
    per_class_accuracy = compute_per_class_accuracy(conf_matrix)

    if verbose:
        print(
            f"{prefix} Loss: {avg_loss:.4f} | "
            f"{prefix} Accuracy: {accuracy * 100:.2f}% "
            f"({num_correct}/{total_samples})"
        )

    return EvaluationResult(
        loss=avg_loss,
        accuracy=accuracy,
        confusion_matrix=conf_matrix,
        per_class_accuracy=per_class_accuracy,
        predictions=all_predictions,
        true_labels=all_labels,
    )


def _build_metrics_template(
    cnn_config: CNNConfig,
    train_config: TrainConfig,
    num_classes: int,
    device: torch.device,
    run_paths: dict[str, Any],
    train_path: Path,
    test_path: Path,
) -> dict[str, Any]:
    return {
        "config": {
            "source_model": "pytorch",
            "epochs": int(train_config.epochs),
            "learning_rate": float(train_config.learning_rate),
            "batch_size": int(train_config.batch_size),
            "optimizer_name": train_config.optimizer_name,
            "momentum": float(train_config.momentum),
            "weight_decay": float(train_config.weight_decay),
            "num_workers": int(train_config.num_workers),
            "use_amp": bool(train_config.use_amp),
            "seed": int(train_config.seed),
            "device": str(device),
            "image_inputsize": list(cnn_config.image_inputsize),
            "kernel_shape": list(cnn_config.kernel_shape),
            "widths": [int(w) for w in cnn_config.widths],
            "hidden_layerwidths": [int(w) for w in cnn_config.hidden_layerwidths],
            "pool_size": list(cnn_config.pool_size),
            "stride": list(cnn_config.stride),
            "pad": int(cnn_config.pad),
            "output_size": [int(num_classes), 1],
            "output_classes": int(num_classes),
            "has_test_data": True,
            "numpy_weight_path": train_config.numpy_weight_path,
        },
        "paths": {
            "train_path": str(train_path),
            "test_path": str(test_path),
            "run_dir": str(run_paths["run_dir"]),
            "weights_dir": str(run_paths["weights_dir"]),
            "metrics_json": str(run_paths["metrics_path"]),
            "epoch_file_stem": str(run_paths["epoch_file_stem"]),
            "final_weights": str(run_paths["final_weights_path"]),
            "initial_weights": None,
        },
        "training": {
            "epoch_loss": [],
            "epoch_accuracy": [],
            "epoch_accuracy_percent": [],
            "batch_loss": [],
        },
        "test": {
            "epoch_loss": [],
            "epoch_accuracy": [],
        },
        "epochs": [],
    }


def run_training_experiment(
    cnn_config: CNNConfig,
    train_config: TrainConfig,
    data_root: str | Path = ".",
    weight_root: str | Path = ".",
):
    seed_everything(train_config.seed)

    train_path = build_dataset_path(
        split="train",
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        root=data_root,
    )
    test_path = build_dataset_path(
        split="test",
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        root=data_root,
    )

    standalone_save_path = build_weight_path(
        widths=cnn_config.widths,
        hidden_layerwidths=cnn_config.hidden_layerwidths,
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        root=weight_root,
    )

    run_paths = prepare_pytorch_run_paths(
        results_dir=train_config.results_dir,
        widths=cnn_config.widths,
        hidden_layerwidths=cnn_config.hidden_layerwidths,
        image_inputsize=cnn_config.image_inputsize,
        output_classes=cnn_config.output_classes,
        run_name=train_config.run_name,
    )

    device = get_device()
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    train_loader, test_loader, num_classes = make_loaders(
        train_path=train_path,
        test_path=test_path,
        batch_size=train_config.batch_size,
        device=device,
        num_workers=train_config.num_workers,
    )

    model = SameArchitectureCNN(
        image_inputsize=cnn_config.image_inputsize,
        kernel_shape=cnn_config.kernel_shape,
        widths=cnn_config.widths,
        pool_size=cnn_config.pool_size,
        stride=cnn_config.stride,
        output_classes=num_classes,
        hidden_layerwidths=cnn_config.hidden_layerwidths,
        pad=cnn_config.pad,
    ).to(device)

    if train_config.numpy_weight_path is not None:
        load_numpy_weights_into_pytorch(
            model=model,
            npz_path=train_config.numpy_weight_path,
            device=device,
            strict=True,
            verbose=True,
        )
    elif train_config.load_existing_weights:
        load_candidates = [Path(run_paths["final_weights_path"]), Path(standalone_save_path)]
        for load_path in load_candidates:
            if load_path.exists():
                print(f"Loading existing PyTorch weights from: {load_path}")
                model.load_state_dict(torch.load(load_path, map_location=device))
                break

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, train_config)
    print(
        f"Optimizer: {train_config.optimizer_name} | "
        f"lr={train_config.learning_rate} | "
        f"momentum={train_config.momentum} | "
        f"weight_decay={train_config.weight_decay}"
    )

    print(model)

    Path(run_paths["run_dir"]).mkdir(parents=True, exist_ok=True)
    print(f"Saving run outputs to: {run_paths['run_dir']}")

    metrics = _build_metrics_template(
        cnn_config=cnn_config,
        train_config=train_config,
        num_classes=num_classes,
        device=device,
        run_paths=run_paths,
        train_path=train_path,
        test_path=test_path,
    )

    metrics_path = Path(run_paths["metrics_path"]) if train_config.save_metrics_json else None

    if train_config.save_initial_weights:
        initial_path = save_pytorch_weights(
            model=model,
            output_dir=run_paths["weights_dir"],
            file_stem=str(run_paths["epoch_file_stem"]),
            is_initial=True,
        )
        metrics["paths"]["initial_weights"] = str(initial_path)
        write_metrics_json(metrics_path, metrics)

    epoch_loss_history: list[float] = []
    batch_loss_history: list[float] = []

    start_time = time.perf_counter()
    final_result: EvaluationResult | None = None

    for epoch in range(train_config.epochs):
        epoch_number = epoch + 1
        print(f"Epoch {epoch_number}/{train_config.epochs}")

        (
            train_loss,
            epoch_batch_losses,
            train_samples,
            train_correct,
            train_accuracy,
        ) = train_one_epoch_with_batches(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_amp=train_config.use_amp,
        )

        epoch_loss_history.append(float(train_loss))
        batch_loss_history.extend(float(loss) for loss in epoch_batch_losses)
        metrics["training"]["epoch_loss"].append(float(train_loss))
        metrics["training"]["epoch_accuracy"].append(float(train_accuracy))
        metrics["training"]["epoch_accuracy_percent"].append(float(train_accuracy * 100.0))
        metrics["training"]["batch_loss"].extend(float(loss) for loss in epoch_batch_losses)

        print(
            f"Epoch {epoch_number} Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}% "
            f"({train_correct}/{train_samples})"
        )

        final_result = evaluate(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            verbose=True,
            prefix=f"Epoch {epoch_number} Test",
        )

        metrics["test"]["epoch_loss"].append(float(final_result.loss))
        metrics["test"]["epoch_accuracy"].append(float(final_result.accuracy))

        epoch_record = {
            "epoch": int(epoch_number),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "train_accuracy_percent": float(train_accuracy * 100.0),
            "train_correct": int(train_correct),
            "train_samples": int(train_samples),
            "test_loss": float(final_result.loss),
            "test_accuracy": float(final_result.accuracy),
            "test_accuracy_percent": float(final_result.accuracy * 100.0),
            "test_correct": int(np.trace(final_result.confusion_matrix)),
            "test_samples": int(np.sum(final_result.confusion_matrix)),
        }

        if train_config.save_epoch_weights:
            weights_path = save_pytorch_weights(
                model=model,
                output_dir=run_paths["weights_dir"],
                file_stem=str(run_paths["epoch_file_stem"]),
                epoch_number=epoch_number,
            )
            epoch_record["weights_file"] = str(weights_path)

        metrics["epochs"].append(epoch_record)
        write_metrics_json(metrics_path, metrics)

    end_time = time.perf_counter()
    training_time = float(end_time - start_time)
    print(f"Training Time: {training_time:.4f} seconds")
    metrics["training"]["training_time_seconds"] = training_time

    if train_config.save_final_weights:
        final_weights_path = Path(run_paths["final_weights_path"])
        final_weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), final_weights_path)
        print(f"Saved final PyTorch weights to: {final_weights_path}")
        metrics["paths"]["final_weights"] = str(final_weights_path)

    if final_result is None:
        final_result = evaluate(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            verbose=False,
        )

    metrics["final_test"] = {
        "loss": float(final_result.loss),
        "accuracy": float(final_result.accuracy),
        "correct": int(np.trace(final_result.confusion_matrix)),
        "samples": int(np.sum(final_result.confusion_matrix)),
        "confusion_matrix": final_result.confusion_matrix.tolist(),
        "per_class_accuracy": final_result.per_class_accuracy.tolist(),
    }
    write_metrics_json(metrics_path, metrics)

    num_correct = int(np.trace(final_result.confusion_matrix))
    total = int(np.sum(final_result.confusion_matrix))

    print(f"\nTest Loss: {final_result.loss:.4f}")
    print(f"Correct Predictions: {num_correct}/{total}")
    print(f"Accuracy: {final_result.accuracy:.4%}")

    print("\nPer-Class Accuracy:")
    for class_idx, class_acc in enumerate(final_result.per_class_accuracy):
        class_total = np.sum(final_result.confusion_matrix[class_idx, :])
        class_correct = final_result.confusion_matrix[class_idx, class_idx]
        print(f"Class {class_idx}: {class_correct}/{class_total} ({class_acc:.4%})")

    print("\nConfusion Matrix:")
    print(final_result.confusion_matrix)

    if train_config.plot_results:
        plot_confusion_matrix(final_result.confusion_matrix)
        plot_loss_curves(epoch_loss_history, batch_loss_history)

    return model, final_result, epoch_loss_history, batch_loss_history, metrics
