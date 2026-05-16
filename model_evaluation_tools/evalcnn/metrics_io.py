from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .models import ModelRun


def find_metrics_jsons(root: str | Path = "training_runs") -> List[Path]:
    """Find metrics.json files recursively, sorted for deterministic output."""
    root = Path(root)
    if root.is_file():
        return [root]
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("metrics.json") if path.is_file())


def _infer_source_model(raw: dict, path: Path) -> str:
    config = raw.get("config", {})
    explicit = config.get("source_model")
    if explicit:
        return str(explicit).lower()

    joined = " ".join(
        str(value).lower()
        for value in [path, raw.get("paths", {}).get("run_dir", ""), raw.get("paths", {}).get("weights_dir", "")]
    )
    if "pytorch" in joined or ".pt" in joined:
        return "pytorch"
    if "numpy" in joined or "trained_parameters" in joined or ".npz" in joined:
        return "numpy"
    return "unknown"


def _default_label(raw: dict, path: Path, source_model: str) -> str:
    config = raw.get("config", {})
    widths = config.get("widths")
    hidden = config.get("hidden_layerwidths")
    epochs = config.get("epochs")
    lr = config.get("learning_rate")

    if source_model == "pytorch":
        base = "PyTorch"
        device = config.get("device")
        if device:
            base += f" ({device})"
    elif source_model == "numpy":
        workers = config.get("num_workers")
        base = "NumPy"
        if workers:
            base += f" ({workers} workers)"
    else:
        base = path.parent.name or path.stem

    details = []
    if widths is not None:
        details.append(f"conv={widths}")
    if hidden is not None:
        details.append(f"fc={hidden}")
    if lr is not None:
        details.append(f"lr={lr}")
    if epochs is not None:
        details.append(f"epochs={epochs}")

    return base + (" | " + ", ".join(details) if details else "")


def load_metric_run(path: str | Path, label: Optional[str] = None) -> ModelRun:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as file:
        raw = json.load(file)

    source_model = _infer_source_model(raw, path)
    label = label or _default_label(raw, path, source_model)

    return ModelRun(
        label=label,
        source_path=path,
        source_model=source_model,
        config=raw.get("config", {}),
        paths=raw.get("paths", {}),
        training=raw.get("training", {}),
        test=raw.get("test", {}),
        epochs=raw.get("epochs", []),
        final_test=raw.get("final_test", {}),
    )


def load_metric_runs(paths: Sequence[str | Path], labels: Optional[Sequence[str]] = None) -> List[ModelRun]:
    if labels is not None and len(labels) != len(paths):
        raise ValueError("If labels are provided, the number of labels must match the number of metric paths.")

    runs = []
    for index, path in enumerate(paths):
        label = labels[index] if labels is not None else None
        runs.append(load_metric_run(path, label=label))
    return runs
