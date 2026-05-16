from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from .analysis import summarize_runs
from .models import ModelRun


def _save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def _epochs(values: List[float]) -> List[int]:
    return list(range(1, len(values) + 1))


def _rolling_average(values: List[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    window = max(1, min(int(window), arr.size))
    if window == 1:
        return arr
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_epoch_train_loss_comparison(runs: List[ModelRun], path: Path) -> Optional[Path]:
    if not any(run.epoch_train_loss for run in runs):
        return None
    plt.figure(figsize=(8, 5))
    for run in runs:
        values = run.epoch_train_loss
        if values:
            plt.plot(_epochs(values), values, marker="o", label=run.label)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss by Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(path)
    return path


def plot_epoch_test_loss_comparison(runs: List[ModelRun], path: Path) -> Optional[Path]:
    if not any(run.epoch_test_loss for run in runs):
        return None
    plt.figure(figsize=(8, 5))
    for run in runs:
        values = run.epoch_test_loss
        if values:
            plt.plot(_epochs(values), values, marker="o", label=run.label)
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss")
    plt.title("Test Loss by Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(path)
    return path


def plot_test_accuracy_comparison(runs: List[ModelRun], path: Path) -> Optional[Path]:
    if not any(run.epoch_test_accuracy for run in runs):
        return None
    plt.figure(figsize=(8, 5))
    for run in runs:
        values = [v * 100.0 for v in run.epoch_test_accuracy]
        if values:
            plt.plot(_epochs(values), values, marker="o", label=run.label)
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Test Accuracy by Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(path)
    return path


def plot_generalization_gap(runs: List[ModelRun], path: Path) -> Optional[Path]:
    has_gap = False
    plt.figure(figsize=(8, 5))
    for run in runs:
        train = run.epoch_train_loss
        test = run.epoch_test_loss
        n = min(len(train), len(test))
        if n == 0:
            continue
        gaps = [test[i] - train[i] for i in range(n)]
        plt.plot(list(range(1, n + 1)), gaps, marker="o", label=run.label)
        has_gap = True
    if not has_gap:
        plt.close()
        return None
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss - Train Loss")
    plt.title("Generalization Gap by Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(path)
    return path


def plot_batch_loss_smoothed(runs: List[ModelRun], path: Path, smooth_window: int = 25) -> Optional[Path]:
    if not any(run.batch_loss for run in runs):
        return None
    plt.figure(figsize=(9, 5))
    for run in runs:
        values = run.batch_loss
        if not values:
            continue
        smoothed = _rolling_average(values, smooth_window)
        x_start = smooth_window if len(values) >= smooth_window else 1
        x = list(range(x_start, x_start + len(smoothed)))
        plt.plot(x, smoothed, label=run.label)
    plt.xlabel("Batch Step")
    plt.ylabel("Smoothed Batch Loss")
    plt.title(f"Batch Loss Rolling Average (window={smooth_window})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    _save_current_figure(path)
    return path


def plot_final_accuracy_bar(runs: List[ModelRun], path: Path) -> Optional[Path]:
    labels = []
    values = []
    for run in runs:
        acc = run.final_test_accuracy
        if acc is not None:
            labels.append(run.label)
            values.append(acc * 100.0)
    if not values:
        return None
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel("Final Test Accuracy (%)")
    plt.title("Final Test Accuracy")
    plt.xticks(rotation=0, ha="center")
    for index, value in enumerate(values):
        plt.text(index, value, f"{value:.2f}%", ha="center", va="bottom")
    _save_current_figure(path)
    return path


def plot_final_loss_bar(runs: List[ModelRun], path: Path) -> Optional[Path]:
    labels = []
    train_values = []
    test_values = []
    for run in runs:
        if run.final_train_loss is None and run.final_test_loss is None:
            continue
        labels.append(run.label)
        train_values.append(np.nan if run.final_train_loss is None else run.final_train_loss)
        test_values.append(np.nan if run.final_test_loss is None else run.final_test_loss)
    if not labels:
        return None
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, train_values, width, label="Train")
    plt.bar(x + width / 2, test_values, width, label="Test")
    plt.ylabel("Final Loss")
    plt.title("Final Training and Test Loss")
    plt.xticks(x, labels, rotation=0, ha="center")
    plt.legend()
    _save_current_figure(path)
    return path


def plot_loss_reduction_bar(runs: List[ModelRun], path: Path) -> Optional[Path]:
    labels = []
    values = []
    for run in runs:
        start = run.initial_train_loss
        end = run.final_train_loss
        if start is None or end is None or start == 0:
            continue
        labels.append(run.label)
        values.append((start - end) / start * 100.0)
    if not values:
        return None
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel("Training Loss Reduction (%)")
    plt.title("Training Loss Reduction")
    plt.xticks(rotation=0, ha="center")
    for index, value in enumerate(values):
        plt.text(index, value, f"{value:.2f}%", ha="center", va="bottom")
    _save_current_figure(path)
    return path


def plot_training_time_bar(runs: List[ModelRun], path: Path) -> Optional[Path]:
    labels = []
    values = []
    for run in runs:
        seconds = run.training_time_seconds
        if seconds is not None:
            labels.append(run.label)
            values.append(seconds)
    if not values:
        return None
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel("Training Time (seconds)")
    plt.title("Training Time")
    plt.xticks(rotation=0, ha="center")
    for index, value in enumerate(values):
        plt.text(index, value, f"{value:.2f}s", ha="center", va="bottom")
    _save_current_figure(path)
    return path


def generate_all_charts(runs: List[ModelRun], output_dir: str | Path, smooth_window: int = 25) -> Dict[str, str]:
    output_dir = Path(output_dir)
    chart_dir = output_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    chart_specs = [
        ("epoch_train_loss_comparison", lambda: plot_epoch_train_loss_comparison(runs, chart_dir / "01_epoch_train_loss_comparison.png")),
        ("epoch_test_loss_comparison", lambda: plot_epoch_test_loss_comparison(runs, chart_dir / "02_epoch_test_loss_comparison.png")),
        ("test_accuracy_comparison", lambda: plot_test_accuracy_comparison(runs, chart_dir / "03_test_accuracy_comparison.png")),
        ("generalization_gap", lambda: plot_generalization_gap(runs, chart_dir / "04_generalization_gap.png")),
        ("batch_loss_smoothed", lambda: plot_batch_loss_smoothed(runs, chart_dir / "05_batch_loss_smoothed.png", smooth_window=smooth_window)),
        ("final_accuracy_bar", lambda: plot_final_accuracy_bar(runs, chart_dir / "06_final_accuracy_bar.png")),
        ("final_loss_bar", lambda: plot_final_loss_bar(runs, chart_dir / "07_final_loss_bar.png")),
        ("loss_reduction_bar", lambda: plot_loss_reduction_bar(runs, chart_dir / "08_loss_reduction_bar.png")),
        ("training_time_bar", lambda: plot_training_time_bar(runs, chart_dir / "09_training_time_bar.png")),
    ]

    manifest: Dict[str, str] = {}
    for key, plot_fn in chart_specs:
        path = plot_fn()
        if path is not None:
            manifest[key] = str(path.relative_to(output_dir))

    with open(output_dir / "chart_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    return manifest
