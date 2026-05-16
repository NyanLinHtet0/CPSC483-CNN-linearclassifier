from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ShapeCheckItem:
    name: str
    saved_shape: tuple[int, ...]
    expected_shape: tuple[int, ...]
    compatible: bool
    note: str = ""


@dataclass
class NumpyWeightCheckReport:
    path: str
    compatible: bool
    items: list[ShapeCheckItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_if_not_compatible(self) -> None:
        if self.compatible:
            return

        lines = [f"NumPy weight file is not compatible: {self.path}"]
        for error in self.errors:
            lines.append(f"- {error}")

        for item in self.items:
            if not item.compatible:
                lines.append(
                    f"- {item.name}: saved {item.saved_shape}, expected {item.expected_shape}. {item.note}"
                )

        raise ValueError("\n".join(lines))

    def print_summary(self) -> None:
        status = "compatible" if self.compatible else "NOT compatible"
        print(f"NumPy weight check: {status}")
        print(f"File: {self.path}")

        if self.warnings:
            print("Warnings:")
            for warning in self.warnings:
                print(f"  - {warning}")

        if self.errors:
            print("Errors:")
            for error in self.errors:
                print(f"  - {error}")

        for item in self.items:
            mark = "OK" if item.compatible else "BAD"
            extra = f" | {item.note}" if item.note else ""
            print(
                f"  [{mark}] {item.name}: saved {item.saved_shape} "
                f"-> expected {item.expected_shape}{extra}"
            )


def _object_or_array_to_list(value: Any) -> list[np.ndarray]:
    """
    Handles both formats:
        - object arrays where each element is one layer's parameter array
        - plain arrays from older/simple one-layer saves
    """
    arr = np.asarray(value, dtype=object) if getattr(value, "dtype", None) == object else value

    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return [np.asarray(item) for item in arr.tolist()]

    return [np.asarray(arr)]


def load_numpy_parameter_blocks(npz_path: str | Path) -> dict[str, list[np.ndarray]]:
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)

    required_keys = ["conv_kernels", "conv_biases", "dense_weights", "dense_biases"]
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(
            f"Missing key(s) in NumPy parameter file {npz_path}: {missing}. "
            f"Expected keys: {required_keys}."
        )

    return {
        "conv_kernels": _object_or_array_to_list(data["conv_kernels"]),
        "conv_biases": _object_or_array_to_list(data["conv_biases"]),
        "dense_weights": _object_or_array_to_list(data["dense_weights"]),
        "dense_biases": _object_or_array_to_list(data["dense_biases"]),
    }


def _conv_modules(model: nn.Module) -> list[nn.Conv2d]:
    if hasattr(model, "conv_stages"):
        return [stage[0] for stage in model.conv_stages]

    return [module for module in model.modules() if isinstance(module, nn.Conv2d)]


def _dense_modules(model: nn.Module) -> list[nn.Linear]:
    if hasattr(model, "dense_stack"):
        return [module for module in model.dense_stack if isinstance(module, nn.Linear)]

    return [module for module in model.modules() if isinstance(module, nn.Linear)]


def _add_shape_item(
    report: NumpyWeightCheckReport,
    name: str,
    saved_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    compatible: bool,
    note: str = "",
) -> None:
    report.items.append(
        ShapeCheckItem(
            name=name,
            saved_shape=tuple(int(x) for x in saved_shape),
            expected_shape=tuple(int(x) for x in expected_shape),
            compatible=bool(compatible),
            note=note,
        )
    )


def check_numpy_weight_compatibility(
    model: nn.Module,
    npz_path: str | Path,
) -> NumpyWeightCheckReport:
    """
    Checks whether a saved NumPy CNN .npz parameter file can be loaded into
    the current PyTorch model.

    It checks:
        - required .npz keys
        - number of conv and dense layers
        - conv kernel shapes
        - conv bias shapes after flattening from (C, 1, 1) to (C,)
        - dense weight shapes
        - dense bias shapes after flattening from (C, 1) to (C,)
    """
    npz_path = Path(npz_path)
    report = NumpyWeightCheckReport(path=str(npz_path), compatible=False)

    try:
        blocks = load_numpy_parameter_blocks(npz_path)
    except Exception as exc:  # Keep this user-facing and readable.
        report.errors.append(str(exc))
        return report

    conv_layers = _conv_modules(model)
    dense_layers = _dense_modules(model)

    conv_kernels = blocks["conv_kernels"]
    conv_biases = blocks["conv_biases"]
    dense_weights = blocks["dense_weights"]
    dense_biases = blocks["dense_biases"]

    if len(conv_kernels) != len(conv_layers):
        report.errors.append(
            f"Saved file has {len(conv_kernels)} convolution layer(s), "
            f"but model has {len(conv_layers)}."
        )

    if len(conv_biases) != len(conv_layers):
        report.errors.append(
            f"Saved file has {len(conv_biases)} convolution bias block(s), "
            f"but model has {len(conv_layers)}."
        )

    if len(dense_weights) != len(dense_layers):
        report.errors.append(
            f"Saved file has {len(dense_weights)} dense weight layer(s), "
            f"but model has {len(dense_layers)}."
        )

    if len(dense_biases) != len(dense_layers):
        report.errors.append(
            f"Saved file has {len(dense_biases)} dense bias block(s), "
            f"but model has {len(dense_layers)}."
        )

    for index, (saved, layer) in enumerate(zip(conv_kernels, conv_layers), start=1):
        saved_shape = tuple(saved.shape)
        expected_shape = tuple(layer.weight.shape)
        _add_shape_item(
            report,
            name=f"conv{index}.weight",
            saved_shape=saved_shape,
            expected_shape=expected_shape,
            compatible=(saved_shape == expected_shape),
        )

    for index, (saved, layer) in enumerate(zip(conv_biases, conv_layers), start=1):
        saved_flat_shape = tuple(np.asarray(saved).reshape(-1).shape)
        expected_shape = tuple(layer.bias.shape)
        _add_shape_item(
            report,
            name=f"conv{index}.bias",
            saved_shape=tuple(np.asarray(saved).shape),
            expected_shape=expected_shape,
            compatible=(saved_flat_shape == expected_shape),
            note="NumPy conv bias may be saved as (out_channels, 1, 1); PyTorch uses (out_channels,).",
        )

    for index, (saved, layer) in enumerate(zip(dense_weights, dense_layers), start=1):
        saved_shape = tuple(saved.shape)
        expected_shape = tuple(layer.weight.shape)
        _add_shape_item(
            report,
            name=f"dense{index}.weight",
            saved_shape=saved_shape,
            expected_shape=expected_shape,
            compatible=(saved_shape == expected_shape),
        )

    for index, (saved, layer) in enumerate(zip(dense_biases, dense_layers), start=1):
        saved_flat_shape = tuple(np.asarray(saved).reshape(-1).shape)
        expected_shape = tuple(layer.bias.shape)
        _add_shape_item(
            report,
            name=f"dense{index}.bias",
            saved_shape=tuple(np.asarray(saved).shape),
            expected_shape=expected_shape,
            compatible=(saved_flat_shape == expected_shape),
            note="NumPy dense bias may be saved as (out_features, 1); PyTorch uses (out_features,).",
        )

    report.compatible = (len(report.errors) == 0) and all(item.compatible for item in report.items)
    return report


def load_numpy_weights_into_pytorch(
    model: nn.Module,
    npz_path: str | Path,
    device: torch.device | str | None = None,
    strict: bool = True,
    verbose: bool = True,
) -> NumpyWeightCheckReport:
    """
    Loads a NumPy CNN .npz parameter file into the current PyTorch model.

    This is meant for your case where the architecture is assumed to be the same,
    but the function still checks shapes before copying anything.
    """
    report = check_numpy_weight_compatibility(model, npz_path)

    if verbose:
        report.print_summary()

    if strict:
        report.raise_if_not_compatible()
    elif not report.compatible:
        return report

    blocks = load_numpy_parameter_blocks(npz_path)
    conv_layers = _conv_modules(model)
    dense_layers = _dense_modules(model)

    target_device = torch.device(device) if device is not None else next(model.parameters()).device

    with torch.no_grad():
        for layer, saved_weight, saved_bias in zip(
            conv_layers,
            blocks["conv_kernels"],
            blocks["conv_biases"],
        ):
            weight_tensor = torch.as_tensor(
                np.asarray(saved_weight, dtype=np.float32),
                dtype=layer.weight.dtype,
                device=target_device,
            )
            bias_tensor = torch.as_tensor(
                np.asarray(saved_bias, dtype=np.float32).reshape(-1),
                dtype=layer.bias.dtype,
                device=target_device,
            )
            layer.weight.copy_(weight_tensor)
            layer.bias.copy_(bias_tensor)

        for layer, saved_weight, saved_bias in zip(
            dense_layers,
            blocks["dense_weights"],
            blocks["dense_biases"],
        ):
            weight_tensor = torch.as_tensor(
                np.asarray(saved_weight, dtype=np.float32),
                dtype=layer.weight.dtype,
                device=target_device,
            )
            bias_tensor = torch.as_tensor(
                np.asarray(saved_bias, dtype=np.float32).reshape(-1),
                dtype=layer.bias.dtype,
                device=target_device,
            )
            layer.weight.copy_(weight_tensor)
            layer.bias.copy_(bias_tensor)

    if verbose:
        print(f"Loaded NumPy weights into PyTorch model from: {npz_path}")

    return report
