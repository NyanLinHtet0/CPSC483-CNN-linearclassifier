from __future__ import annotations

import os
import re
from collections import OrderedDict
from pathlib import Path

from .config import ModelConfig
from .torch_model import TorchDigitCNN, resolve_device


def validate_parameter_file(parameter_path: str):
    if not os.path.exists(parameter_path):
        raise FileNotFoundError(
            f"Could not find parameter file: {parameter_path}\n"
            "Put the .pt file next to drawtorch.py, pass the correct path into main(), "
            "or change DEFAULT_PARAMETER_PATH in drawtorch.py."
        )

    suffix = Path(parameter_path).suffix.lower()
    if suffix not in {".pt", ".pth"}:
        raise ValueError(
            f"Expected a PyTorch .pt/.pth parameter file, got: {parameter_path}\n"
            "This PyTorch version of digit_canvas no longer loads the old .npz parameters."
        )


def _torch_load_cpu(parameter_path: str):
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is not installed. Install CUDA PyTorch first, for example:\n"
            "python -m pip install torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu128"
        ) from exc

    try:
        return torch.load(parameter_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(parameter_path, map_location="cpu")


def _extract_state_dict(raw):
    # Supports either:
    #   torch.save(model.state_dict(), path)
    # or:
    #   torch.save({"model_state_dict": model.state_dict(), ...}, path)
    if isinstance(raw, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break

    if not isinstance(raw, dict):
        raise ValueError("The .pt file does not look like a PyTorch state_dict or checkpoint dict.")

    cleaned = OrderedDict()
    for key, value in raw.items():
        clean_key = str(key)
        for prefix in ("module.", "_orig_mod."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]
        cleaned[clean_key] = value

    return cleaned


def _remap_conv_stages_to_conv_stack(state_dict: dict):
    """
    Supports checkpoints saved from either naming style:

        conv_stages.0.0.weight  -> conv_stack.0.weight
        conv_stages.1.0.weight  -> conv_stack.3.weight

    This lets drawtorch.py load models trained with a ModuleList of stages while
    the draw model uses one Sequential conv_stack:
        Conv -> ReLU -> Pool
        Conv -> ReLU -> Pool
    """
    has_conv_stack = any(str(key).startswith("conv_stack.") for key in state_dict.keys())
    has_conv_stages = any(str(key).startswith("conv_stages.") for key in state_dict.keys())

    if has_conv_stack or not has_conv_stages:
        return state_dict

    remapped = OrderedDict()

    for key, value in state_dict.items():
        key = str(key)
        match = re.match(r"^conv_stages\.(\d+)\.0\.(weight|bias)$", key)

        if match:
            stage_index = int(match.group(1))
            param_name = match.group(2)

            # In the new conv_stack, each stage is:
            #   stage 0 -> Conv at index 0
            #   stage 1 -> Conv at index 3
            #   stage 2 -> Conv at index 6
            conv_stack_index = stage_index * 3
            remapped[f"conv_stack.{conv_stack_index}.{param_name}"] = value
        else:
            remapped[key] = value

    return remapped


def load_state_dict(parameter_path: str):
    validate_parameter_file(parameter_path)
    raw = _torch_load_cpu(parameter_path)
    state_dict = _extract_state_dict(raw)
    state_dict = _remap_conv_stages_to_conv_stack(state_dict)
    return state_dict


def _sorted_weight_keys(state_dict: dict, prefix: str) -> list[str]:
    pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.weight$")
    keyed_indices = []

    for key in state_dict.keys():
        match = pattern.match(str(key))
        if match:
            keyed_indices.append((int(match.group(1)), str(key)))

    keyed_indices.sort(key=lambda item: item[0])
    return [key for _, key in keyed_indices]


def _infer_from_state_dict(state_dict: dict):
    conv_weight_keys = _sorted_weight_keys(state_dict, "conv_stack")
    dense_weight_keys = _sorted_weight_keys(state_dict, "dense_stack")

    if not conv_weight_keys:
        raise ValueError(
            "Could not find conv_stack.*.weight keys in the .pt file. "
            "This loader supports checkpoints saved from TorchDigitCNN, "
            "SameArchitectureCNN with conv_stack, or SameArchitectureCNN with conv_stages."
        )

    if not dense_weight_keys:
        raise ValueError(
            "Could not find dense_stack.*.weight keys in the .pt file. "
            "This loader expects weights saved from the PyTorch SameArchitectureCNN/TorchDigitCNN class."
        )

    conv_weights = [state_dict[key] for key in conv_weight_keys]
    dense_weights = [state_dict[key] for key in dense_weight_keys]

    first_conv = conv_weights[0]
    kernel_shape = (int(first_conv.shape[2]), int(first_conv.shape[3]))
    widths = [int(weight.shape[0]) for weight in conv_weights]

    hidden_layerwidths = [int(weight.shape[0]) for weight in dense_weights[:-1]]
    output_classes = int(dense_weights[-1].shape[0])
    output_size = (output_classes, 1)

    return kernel_shape, widths, hidden_layerwidths, output_size


def infer_model_config(
    parameter_path: str,
    image_inputsize: tuple[int, int],
    pool_size: tuple[int, int],
    stride: tuple[int, int],
    device: str = "auto",
    pad: int = 1,
) -> ModelConfig:
    state_dict = load_state_dict(parameter_path)
    kernel_shape, widths, hidden_layerwidths, output_size = _infer_from_state_dict(state_dict)

    return ModelConfig(
        image_inputsize=tuple(int(x) for x in image_inputsize),
        kernel_shape=kernel_shape,
        widths=widths,
        hidden_layerwidths=hidden_layerwidths,
        pool_size=tuple(int(x) for x in pool_size),
        stride=tuple(int(x) for x in stride),
        output_size=output_size,
        parameter_path=parameter_path,
        pad=int(pad),
        device=str(resolve_device(device)),
    )


def _raise_clear_shape_error(exc: Exception, model: TorchDigitCNN, state_dict: dict):
    dense0 = state_dict.get("dense_stack.0.weight")
    saved_dense_shape = tuple(dense0.shape) if dense0 is not None else None
    expected_dense_shape = tuple(model.dense_stack[0].weight.shape)

    raise ValueError(
        "The checkpoint architecture does not match the draw model.\n"
        f"Expected first dense weight shape: {expected_dense_shape}\n"
        f"Saved first dense weight shape: {saved_dense_shape}\n"
        "For image_inputsize=(20, 20) and widths=[32, 64], the new "
        "pool-every-conv architecture expects flatten_size=1600.\n"
        "Make sure you are loading the newly trained file, e.g.:\n"
        "  trained_torch_pool_each_conv_widths=[32, 64]_fc=[128, 64]_input(20, 20)_ysize=10.pt\n"
        "Do not load the old final-pool-only checkpoint."
    ) from exc


def build_model(config: ModelConfig):
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for this draw.py version. Install it before running the app."
        ) from exc

    model = TorchDigitCNN(
        image_inputsize=config.image_inputsize,
        kernel_shape=config.kernel_shape,
        widths=config.widths,
        hidden_layerwidths=config.hidden_layerwidths,
        pool_size=config.pool_size,
        stride=config.stride,
        output_classes=config.output_classes,
        pad=config.pad,
        device=config.device,
    )

    state_dict = load_state_dict(config.parameter_path)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        _raise_clear_shape_error(exc, model, state_dict)

    model.to(resolve_device(config.device))
    model.eval()

    if next(model.parameters()).device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Loaded PyTorch model on CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("Loaded PyTorch model on CPU. If you expected CUDA, reinstall the CUDA PyTorch wheel.")

    print("Architecture:", model.architecture_dict())
    return model
