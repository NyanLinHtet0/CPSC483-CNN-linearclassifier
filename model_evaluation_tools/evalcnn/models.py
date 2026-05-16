from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ModelRun:
    """Clean in-memory representation of one metrics.json training run."""

    label: str
    source_path: Path
    source_model: str
    config: Dict[str, Any]
    paths: Dict[str, Any]
    training: Dict[str, Any]
    test: Dict[str, Any]
    epochs: List[Dict[str, Any]] = field(default_factory=list)
    final_test: Dict[str, Any] = field(default_factory=dict)

    @property
    def epoch_train_loss(self) -> List[float]:
        values = self.training.get("epoch_loss", [])
        return [float(v) for v in values]

    @property
    def batch_loss(self) -> List[float]:
        values = self.training.get("batch_loss", [])
        return [float(v) for v in values]

    @property
    def epoch_test_loss(self) -> List[float]:
        values = self.test.get("epoch_loss")
        if values is None:
            values = [row.get("test_loss") for row in self.epochs if row.get("test_loss") is not None]
        return [float(v) for v in values]

    @property
    def epoch_test_accuracy(self) -> List[float]:
        values = self.test.get("epoch_accuracy")
        if values is None:
            values = [row.get("test_accuracy") for row in self.epochs if row.get("test_accuracy") is not None]
        return [float(v) for v in values]

    @property
    def num_epochs(self) -> int:
        return max(
            len(self.epoch_train_loss),
            len(self.epoch_test_loss),
            len(self.epoch_test_accuracy),
            len(self.epochs),
        )

    @property
    def final_train_loss(self) -> Optional[float]:
        losses = self.epoch_train_loss
        return losses[-1] if losses else None

    @property
    def initial_train_loss(self) -> Optional[float]:
        losses = self.epoch_train_loss
        return losses[0] if losses else None

    @property
    def final_test_loss(self) -> Optional[float]:
        if "loss" in self.final_test:
            return float(self.final_test["loss"])
        losses = self.epoch_test_loss
        return losses[-1] if losses else None

    @property
    def final_test_accuracy(self) -> Optional[float]:
        if "accuracy" in self.final_test:
            return float(self.final_test["accuracy"])
        accuracies = self.epoch_test_accuracy
        return accuracies[-1] if accuracies else None

    @property
    def training_time_seconds(self) -> Optional[float]:
        value = self.training.get("training_time_seconds")
        if value is None:
            value = self.config.get("training_time_seconds")
        return float(value) if value is not None else None

    @property
    def learning_rate(self) -> Optional[float]:
        value = self.config.get("learning_rate")
        return float(value) if value is not None else None

    @property
    def batch_size(self) -> Optional[int]:
        value = self.config.get("batch_size")
        return int(value) if value is not None else None

    @property
    def device(self) -> str:
        return str(self.config.get("device", "cpu_or_numpy"))
