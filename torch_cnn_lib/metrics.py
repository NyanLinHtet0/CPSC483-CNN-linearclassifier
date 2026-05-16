from dataclasses import dataclass

import numpy as np


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float
    confusion_matrix: np.ndarray
    per_class_accuracy: np.ndarray
    predictions: np.ndarray
    true_labels: np.ndarray


def build_confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)

    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1

    return matrix


def compute_per_class_accuracy(conf_matrix: np.ndarray) -> np.ndarray:
    per_class_accuracy = []

    for class_idx in range(conf_matrix.shape[0]):
        total_for_class = np.sum(conf_matrix[class_idx, :])

        if total_for_class == 0:
            per_class_accuracy.append(0.0)
        else:
            correct_for_class = conf_matrix[class_idx, class_idx]
            per_class_accuracy.append(correct_for_class / total_for_class)

    return np.array(per_class_accuracy)
