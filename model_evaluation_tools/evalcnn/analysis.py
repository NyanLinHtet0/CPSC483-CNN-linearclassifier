from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .models import ModelRun


def _as_pair(value, default=None):
    if value is None:
        return default
    if isinstance(value, int):
        return int(value), int(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return default


def _parse_input_shape_from_paths(run: ModelRun) -> Optional[tuple[int, int]]:
    text = " ".join(str(v) for v in [run.source_path, *run.paths.values()])
    match = re.search(r"input\((\d+)\s*,\s*(\d+)\)", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def estimate_parameter_count(run: ModelRun) -> Optional[int]:
    """
    Estimate parameters from the saved config.

    This assumes the current architecture:
        conv -> ReLU -> maxpool after every conv layer
        dense hidden ReLU stack
        final dense logits
    """
    config = run.config
    widths = config.get("widths")
    hidden = config.get("hidden_layerwidths", [])
    output_size = config.get("output_size")
    output_classes = config.get("output_classes")

    if not widths:
        return None

    image_inputsize = config.get("image_inputsize") or _parse_input_shape_from_paths(run)
    if image_inputsize is None:
        return None

    if len(image_inputsize) == 2:
        input_channels = 1
        height, width = int(image_inputsize[0]), int(image_inputsize[1])
    elif len(image_inputsize) == 3:
        input_channels = int(image_inputsize[0])
        height, width = int(image_inputsize[1]), int(image_inputsize[2])
    else:
        return None

    kernel_shape = _as_pair(config.get("kernel_shape"), default=(3, 3))
    pool_size = _as_pair(config.get("pool_size"), default=(2, 2))
    stride = _as_pair(config.get("stride"), default=(2, 2))
    pad = int(config.get("pad", 1))

    if output_classes is None and output_size is not None:
        if isinstance(output_size, (list, tuple)):
            output_classes = int(output_size[0])
        else:
            output_classes = int(output_size)
    if output_classes is None:
        return None

    kh, kw = kernel_shape
    ph, pw = pool_size
    sh, sw = stride

    total = 0
    current_channels = input_channels
    current_h, current_w = height, width

    for out_channels in widths:
        out_channels = int(out_channels)
        total += out_channels * current_channels * kh * kw + out_channels

        conv_h = current_h + 2 * pad - kh + 1
        conv_w = current_w + 2 * pad - kw + 1
        pool_h = (conv_h - ph) // sh + 1
        pool_w = (conv_w - pw) // sw + 1
        if pool_h <= 0 or pool_w <= 0:
            return None

        current_h, current_w = pool_h, pool_w
        current_channels = out_channels

    flatten_size = current_channels * current_h * current_w
    current_features = flatten_size

    for hidden_width in hidden:
        hidden_width = int(hidden_width)
        total += hidden_width * current_features + hidden_width
        current_features = hidden_width

    output_classes = int(output_classes)
    total += output_classes * current_features + output_classes

    return int(total)


def _percent(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(value) * 100.0


def _loss_reduction(run: ModelRun) -> Optional[float]:
    start = run.initial_train_loss
    end = run.final_train_loss
    if start is None or end is None or start == 0:
        return None
    return (start - end) / start


def summarize_runs(runs: List[ModelRun]) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        rows.append(
            {
                "label": run.label,
                "source_model": run.source_model,
                "device": run.device,
                "epochs": run.num_epochs,
                "learning_rate": run.learning_rate,
                "batch_size": run.batch_size,
                "train_loss_initial": run.initial_train_loss,
                "train_loss_final": run.final_train_loss,
                "test_loss_final": run.final_test_loss,
                "test_accuracy_final": _percent(run.final_test_accuracy),
                "loss_reduction_percent": _percent(_loss_reduction(run)),
                "training_time_seconds": run.training_time_seconds,
                "estimated_parameter_count": estimate_parameter_count(run),
                "metrics_path": str(run.source_path),
            }
        )
    return rows


def build_epoch_rows(runs: List[ModelRun]) -> List[Dict[str, Any]]:
    rows = []
    for run in runs:
        train_losses = run.epoch_train_loss
        test_losses = run.epoch_test_loss
        test_accs = run.epoch_test_accuracy
        max_epochs = max(len(train_losses), len(test_losses), len(test_accs))
        for idx in range(max_epochs):
            train_loss = train_losses[idx] if idx < len(train_losses) else None
            test_loss = test_losses[idx] if idx < len(test_losses) else None
            test_acc = test_accs[idx] if idx < len(test_accs) else None
            rows.append(
                {
                    "label": run.label,
                    "source_model": run.source_model,
                    "epoch": idx + 1,
                    "train_loss": train_loss,
                    "test_loss": test_loss,
                    "test_accuracy_percent": _percent(test_acc),
                    "generalization_gap_test_minus_train": (
                        test_loss - train_loss if test_loss is not None and train_loss is not None else None
                    ),
                }
            )
    return rows


def write_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _format_optional(value, fmt="{:.4f}"):
    if value is None:
        return "N/A"
    try:
        return fmt.format(value)
    except Exception:
        return str(value)


def build_report_markdown(runs: List[ModelRun], chart_manifest: Dict[str, str]) -> str:
    summary = summarize_runs(runs)
    lines = []
    lines.append("# Model Evaluation Summary")
    lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Model | Final Train Loss | Final Test Loss | Final Test Accuracy | Loss Reduction | Parameters | Training Time |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        lines.append(
            "| {label} | {train} | {test} | {acc}% | {reduction}% | {params} | {time} |".format(
                label=row["label"],
                train=_format_optional(row["train_loss_final"]),
                test=_format_optional(row["test_loss_final"]),
                acc=_format_optional(row["test_accuracy_final"]),
                reduction=_format_optional(row["loss_reduction_percent"]),
                params=row["estimated_parameter_count"] if row["estimated_parameter_count"] is not None else "N/A",
                time=(
                    _format_optional(row["training_time_seconds"]) + "s"
                    if row["training_time_seconds"] is not None
                    else "N/A"
                ),
            )
        )

    lines.append("")
    lines.append("## Suggested Figure Captions")
    lines.append("")
    captions = {
        "epoch_train_loss_comparison": "Training loss by epoch. This shows how quickly each implementation reduced cross-entropy loss over the same number of epochs.",
        "epoch_test_loss_comparison": "Test loss by epoch. This helps show whether the model is generalizing rather than only memorizing the training set.",
        "test_accuracy_comparison": "Test accuracy by epoch. This provides a direct comparison of classification performance across implementations.",
        "generalization_gap": "Generalization gap, measured as test loss minus training loss. Values close to zero suggest similar training and test behavior.",
        "batch_loss_smoothed": "Smoothed batch loss. This shows the noisier within-epoch optimization behavior that is hidden by epoch averages.",
        "final_accuracy_bar": "Final test accuracy comparison after the last epoch.",
        "final_loss_bar": "Final training and test loss comparison after the last epoch.",
        "loss_reduction_bar": "Percent reduction in training loss from the first epoch to the final epoch.",
        "training_time_bar": "Training time comparison where timing data is available.",
    }
    figure_number = 1
    for key, caption in captions.items():
        if key in chart_manifest:
            lines.append(f"**Figure {figure_number}.** {caption}")
            lines.append(f"File: `{chart_manifest[key]}`")
            lines.append("")
            figure_number += 1

    lines.append("## Draft Paragraph You Can Adapt")
    lines.append("")
    if len(summary) >= 2:
        best = max(summary, key=lambda row: row["test_accuracy_final"] or -1)
        lines.append(
            "The model evaluation results show that the implementations followed very similar learning behavior across the training run. "
            "Both the epoch-level loss curves and the test accuracy curves can be used to compare optimization behavior, while the generalization-gap chart helps show whether the model was improving on unseen data rather than only the training set. "
            f"In this set of runs, the highest final test accuracy was produced by **{best['label']}**, reaching approximately **{_format_optional(best['test_accuracy_final'])}%**. "
            "Because the charts are generated from the saved `metrics.json` files, the results are easier to reproduce and insert into the report than terminal screenshots."
        )
    else:
        lines.append(
            "The model evaluation charts summarize the training behavior from the saved `metrics.json` file. "
            "The epoch loss curve shows the overall optimization trend, while the test accuracy and test loss curves show how well the model generalized over time. "
            "These outputs can replace terminal screenshots with cleaner figures for the results section."
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- The script does not retrain the models. It reads existing `metrics.json` files.")
    lines.append("- Accuracy is reported as a percentage in the tables and charts.")
    lines.append("- Parameter count is estimated from the architecture config when enough information is available.")
    lines.append("- If a metric is missing from a run, the matching chart is skipped or the missing value is left blank.")

    return "\n".join(lines)
