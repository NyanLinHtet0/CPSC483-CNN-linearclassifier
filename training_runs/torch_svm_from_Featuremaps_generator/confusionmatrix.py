"""
plot_confusion_matrix_from_metrics.py

Generate a matplotlib confusion matrix plot from a metrics JSON file.

Works with:
    SVM format:
        metrics["confusion_matrix"]

    CNN format:
        metrics["final_test"]["confusion_matrix"]

Usage:
    python plot_confusion_matrix_from_metrics.py torch_svm_metrics.json

Save image:
    python plot_confusion_matrix_from_metrics.py torch_svm_metrics.json --save confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_confusion_matrix(metrics_path: str | Path) -> np.ndarray:
    metrics_path = Path(metrics_path)

    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    # SVM metrics format
    if "confusion_matrix" in metrics:
        return np.array(metrics["confusion_matrix"], dtype=int)

    # CNN metrics format
    if "final_test" in metrics and "confusion_matrix" in metrics["final_test"]:
        return np.array(metrics["final_test"]["confusion_matrix"], dtype=int)

    raise KeyError(
        "No confusion matrix found. Expected either "
        "metrics['confusion_matrix'] or metrics['final_test']['confusion_matrix']."
    )


def plot_confusion_matrix(
    conf_matrix: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> None:
    plt.figure(figsize=(6, 5))

    plt.imshow(conf_matrix, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()

    num_classes = conf_matrix.shape[0]
    class_labels = np.arange(num_classes)

    plt.xticks(class_labels)
    plt.yticks(class_labels)

    # Put the count inside each square.
    for true_label in range(num_classes):
        for pred_label in range(num_classes):
            plt.text(
                pred_label,
                true_label,
                str(conf_matrix[true_label, pred_label]),
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved plot to: {save_path}")

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "metrics_path",
        help="Path to metrics JSON file.",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional image output path, like confusion_matrix.png.",
    )
    parser.add_argument(
        "--title",
        default="Confusion Matrix",
        help="Plot title.",
    )

    args = parser.parse_args()

    conf_matrix = load_confusion_matrix(args.metrics_path)

    correct = int(np.trace(conf_matrix))
    total = int(conf_matrix.sum())
    accuracy = correct / max(total, 1)

    print(f"Correct Predictions: {correct}/{total}")
    print(f"Accuracy: {accuracy:.4%}")

    plot_confusion_matrix(
        conf_matrix=conf_matrix,
        title=args.title,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
