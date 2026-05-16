from __future__ import annotations

import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .config import SVMModelConfig
from .torch_svm_model import (
    ConvFeatureExtractorCNN,
    LinearSVMHead,
    TorchSVMDigitModel,
    resolve_device,
)


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for the SVM draw app. Install CUDA PyTorch if you "
            "want GPU inference, for example:\n"
            "python -m pip install torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu128"
        ) from exc
    return torch


def validate_checkpoint_file(path: str | Path, label: str = "checkpoint") -> None:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {label}: {path}")

    suffix = path.suffix.lower()
    if suffix not in {".pt", ".pth"}:
        raise ValueError(f"Expected a .pt/.pth {label}, got: {path}")


def _torch_load(path: str | Path, map_location="cpu") -> Any:
    torch = _import_torch()
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _extract_state_dict(raw: Any, possible_keys: tuple[str, ...]) -> OrderedDict:
    if isinstance(raw, dict):
        for key in possible_keys:
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break

    if not isinstance(raw, dict):
        raise ValueError("Checkpoint does not look like a state_dict or checkpoint dictionary.")

    cleaned = OrderedDict()
    for key, value in raw.items():
        clean_key = str(key)
        for prefix in ("module.", "_orig_mod."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]
        cleaned[clean_key] = value

    return cleaned


def _remap_conv_stack_to_conv_stages(state_dict: dict) -> OrderedDict:
    """
    Allows loading either naming style:
        conv_stages.0.0.weight  -> conv_stages.0.0.weight
        conv_stack.0.weight     -> conv_stages.0.0.weight
        conv_stack.3.weight     -> conv_stages.1.0.weight
    """
    remapped = OrderedDict()

    for key, value in state_dict.items():
        key = str(key)

        stack_match = re.match(r"^conv_stack\.(\d+)\.(weight|bias)$", key)
        if stack_match:
            conv_stack_index = int(stack_match.group(1))
            param_name = stack_match.group(2)

            # In the old conv_stack, each stage is Conv, ReLU, Pool, so conv
            # modules are at 0, 3, 6, ...
            if conv_stack_index % 3 == 0:
                stage_index = conv_stack_index // 3
                remapped[f"conv_stages.{stage_index}.0.{param_name}"] = value
            continue

        remapped[key] = value

    return remapped


def _resolve_cnn_checkpoint_path(
    svm_checkpoint_path: str | Path,
    explicit_cnn_path: str | Path | None,
    saved_cnn_path: str | Path | None,
) -> Path:
    svm_checkpoint_path = Path(svm_checkpoint_path)

    candidate_text = explicit_cnn_path if explicit_cnn_path is not None else saved_cnn_path
    if candidate_text is None or str(candidate_text).strip() == "":
        raise ValueError(
            "No CNN checkpoint path was provided. Either set DEFAULT_CNN_CHECKPOINT_PATH "
            "in draw_torch_svm.py or make sure your SVM checkpoint config contains "
            "checkpoint_path."
        )

    raw = Path(candidate_text)
    candidates = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                Path.cwd() / raw,
                svm_checkpoint_path.parent / raw,
                svm_checkpoint_path.parent.parent / raw,
                raw,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    tried = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find the frozen CNN feature-generator checkpoint. Tried:\n"
        f"{tried}\n"
        "Fix this by setting DEFAULT_CNN_CHECKPOINT_PATH in draw_torch_svm.py."
    )


def read_svm_checkpoint_config(svm_checkpoint_path: str | Path) -> dict:
    validate_checkpoint_file(svm_checkpoint_path, "SVM checkpoint")
    checkpoint = _torch_load(svm_checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise ValueError("SVM checkpoint must be a dictionary saved by feature_torch_svm_runner.py.")

    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(
            "SVM checkpoint does not contain checkpoint['config']. Re-save it from "
            "feature_torch_svm_runner.py or fill SVMModelConfig manually."
        )

    return config


def infer_model_config(
    svm_checkpoint_path: str,
    cnn_checkpoint_path: str | None = None,
    device: str = "auto",
) -> SVMModelConfig:
    """
    Builds the draw config from torch_svm_head.pt.

    The SVM runner already saves the original CNN architecture in checkpoint['config'],
    so this prevents you from manually retyping widths/input size every time.
    """
    saved = read_svm_checkpoint_config(svm_checkpoint_path)

    return SVMModelConfig(
        svm_checkpoint_path=str(svm_checkpoint_path),
        cnn_checkpoint_path=cnn_checkpoint_path or saved.get("checkpoint_path"),
        image_inputsize=tuple(saved.get("image_inputsize", (20, 20))),
        kernel_shape=tuple(saved.get("kernel_shape", (3, 3))),
        widths=list(saved.get("widths", (32, 64))),
        pool_size=tuple(saved.get("pool_size", (2, 2))),
        stride=tuple(saved.get("stride", (2, 2))),
        output_classes=int(saved.get("output_classes", 10)),
        pad=int(saved.get("pad", 1)),
        device=str(resolve_device(device)),
    )


def _load_cnn_weights(feature_model: ConvFeatureExtractorCNN, cnn_checkpoint_path: str | Path, device) -> None:
    validate_checkpoint_file(cnn_checkpoint_path, "CNN checkpoint")
    raw = _torch_load(cnn_checkpoint_path, map_location=device)
    state_dict = _extract_state_dict(raw, ("model_state_dict", "state_dict", "model"))
    state_dict = _remap_conv_stack_to_conv_stages(state_dict)

    # Keep only conv weights. Your SVM path ignores dense_stack entirely.
    conv_state = OrderedDict(
        (key, value) for key, value in state_dict.items() if str(key).startswith("conv_stages.")
    )

    if not conv_state:
        raise ValueError(
            "Could not find convolution weights in the CNN checkpoint. Expected keys like "
            "conv_stages.0.0.weight or conv_stack.0.weight."
        )

    load_result = feature_model.load_state_dict(conv_state, strict=False)

    missing_conv = [key for key in load_result.missing_keys if key.startswith("conv_stages.")]
    if missing_conv:
        raise ValueError(
            "The CNN checkpoint does not match this SVM draw architecture. Missing conv keys:\n"
            + "\n".join(f"  - {key}" for key in missing_conv[:12])
        )


def _load_svm_checkpoint(svm_checkpoint_path: str | Path, device):
    torch = _import_torch()
    validate_checkpoint_file(svm_checkpoint_path, "SVM checkpoint")
    checkpoint = _torch_load(svm_checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError("SVM checkpoint must be a dictionary.")

    if "svm_head_state_dict" not in checkpoint:
        raise ValueError(
            "SVM checkpoint missing 'svm_head_state_dict'. Expected the file saved by "
            "feature_torch_svm_runner.py, usually training_runs/.../torch_svm_head.pt."
        )

    if "feature_mean" not in checkpoint or "feature_std" not in checkpoint:
        raise ValueError(
            "SVM checkpoint missing feature_mean/feature_std. The draw app needs these "
            "to standardize feature maps exactly like training."
        )

    svm_state = _extract_state_dict(checkpoint["svm_head_state_dict"], ())

    linear_weight = svm_state.get("linear.weight")
    if linear_weight is None:
        raise ValueError("SVM head checkpoint is missing linear.weight.")

    input_features = int(linear_weight.shape[1])
    output_classes = int(linear_weight.shape[0])

    head = LinearSVMHead(input_features=input_features, output_classes=output_classes).to(device)
    head.load_state_dict(svm_state, strict=True)
    head.eval()

    mean = checkpoint["feature_mean"]
    std = checkpoint["feature_std"]

    if not isinstance(mean, torch.Tensor):
        mean = torch.tensor(mean, dtype=torch.float32)
    if not isinstance(std, torch.Tensor):
        std = torch.tensor(std, dtype=torch.float32)

    mean = mean.to(device, dtype=torch.float32)
    std = std.to(device, dtype=torch.float32).clamp_min(1e-6)

    if mean.ndim == 1:
        mean = mean.unsqueeze(0)
    if std.ndim == 1:
        std = std.unsqueeze(0)

    if int(mean.shape[1]) != input_features or int(std.shape[1]) != input_features:
        raise ValueError(
            "feature_mean/feature_std shape does not match SVM input features.\n"
            f"SVM input_features: {input_features}\n"
            f"feature_mean shape: {tuple(mean.shape)}\n"
            f"feature_std shape: {tuple(std.shape)}"
        )

    return head, mean, std


def build_model(config: SVMModelConfig) -> TorchSVMDigitModel:
    torch = _import_torch()
    device = resolve_device(config.device)

    svm_checkpoint_path = Path(config.svm_checkpoint_path)
    saved_svm_config = read_svm_checkpoint_config(svm_checkpoint_path)
    cnn_checkpoint_path = _resolve_cnn_checkpoint_path(
        svm_checkpoint_path=svm_checkpoint_path,
        explicit_cnn_path=config.cnn_checkpoint_path,
        saved_cnn_path=saved_svm_config.get("checkpoint_path"),
    )

    feature_model = ConvFeatureExtractorCNN(
        image_inputsize=tuple(config.image_inputsize),
        kernel_shape=tuple(config.kernel_shape),
        widths=list(config.widths),
        pool_size=tuple(config.pool_size),
        stride=tuple(config.stride),
        pad=int(config.pad),
        device=device,
    )

    _load_cnn_weights(feature_model, cnn_checkpoint_path, device)
    svm_head, feature_mean, feature_std = _load_svm_checkpoint(svm_checkpoint_path, device)

    if int(feature_mean.shape[1]) != int(feature_model.flatten_size):
        raise ValueError(
            "SVM feature size does not match the CNN feature extractor output.\n"
            f"CNN flatten_size: {feature_model.flatten_size}\n"
            f"SVM/stat feature size: {feature_mean.shape[1]}\n"
            "This usually means image_inputsize, widths, pool settings, or CNN checkpoint "
            "do not match the model used when you trained the SVM head."
        )

    model = TorchSVMDigitModel(
        feature_model=feature_model,
        svm_head=svm_head,
        feature_mean=feature_mean,
        feature_std=feature_std,
        device=device,
    )
    model.eval()

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"Loaded CNN + SVM draw model on CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("Loaded CNN + SVM draw model on CPU. If you expected CUDA, reinstall CUDA PyTorch.")

    print(f"Loaded CNN feature checkpoint: {cnn_checkpoint_path}")
    print(f"Loaded SVM checkpoint: {svm_checkpoint_path}")
    print("Architecture:", model.architecture_dict())
    return model
