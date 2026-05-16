from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device

    device = str(device).lower().strip()
    if device in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return torch.device(device)


class ConvFeatureExtractorCNN(nn.Module):
    """
    Draw-time CNN feature-map generator.

    This intentionally keeps only the convolution part of your trained CNN:
        Conv2d -> ReLU -> MaxPool2d
        Conv2d -> ReLU -> MaxPool2d
        ...
        Flatten

    The SVM head receives that flattened output. This matches your training runner,
    where features are extracted from model.conv_stages and dense_stack is ignored.
    """

    def __init__(
        self,
        image_inputsize: tuple[int, int] | tuple[int, int, int] = (20, 20),
        kernel_shape: tuple[int, int] = (3, 3),
        widths: Iterable[int] = (32, 64),
        pool_size: tuple[int, int] = (2, 2),
        stride: tuple[int, int] = (2, 2),
        pad: int = 1,
        device: str | torch.device = "auto",
    ):
        super().__init__()

        self.image_inputsize = tuple(int(v) for v in image_inputsize)
        self.kernel_shape = self._normalize_pair(kernel_shape)
        self.widths = [int(w) for w in widths]
        self.pool_size = self._normalize_pair(pool_size)
        self.stride = self._normalize_pair(stride)
        self.pad = int(pad)
        self.device = resolve_device(device)

        # Compatibility flags for the fallback feature-map UI path.
        self.pool_every_layer = True
        self.pool_only_at_end = False
        self.pool_between_convs = True

        if len(self.image_inputsize) == 2:
            input_channels = 1
            image_height, image_width = self.image_inputsize
        elif len(self.image_inputsize) == 3:
            input_channels = int(self.image_inputsize[0])
            image_height, image_width = self.image_inputsize[1:]
        else:
            raise ValueError("image_inputsize must be (H, W) or (C, H, W).")

        if not self.widths:
            raise ValueError("widths must contain at least one convolution width.")

        self.conv_stages = nn.ModuleList()
        current_channels = int(input_channels)

        # Keep this structure compatible with checkpoints that use keys like:
        #   conv_stages.0.0.weight
        #   conv_stages.1.0.weight
        for width in self.widths:
            self.conv_stages.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=current_channels,
                        out_channels=int(width),
                        kernel_size=self.kernel_shape,
                        stride=1,
                        padding=self.pad,
                        bias=True,
                    ),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=self.pool_size, stride=self.stride),
                )
            )
            current_channels = int(width)

        self.flatten_size = self._compute_flatten_size(
            image_height=int(image_height),
            image_width=int(image_width),
            final_channels=current_channels,
        )

        self.to(self.device)
        self.eval()

    @staticmethod
    def _normalize_pair(value) -> tuple[int, int]:
        if isinstance(value, int):
            return int(value), int(value)

        if isinstance(value, (tuple, list)) and len(value) == 2:
            return int(value[0]), int(value[1])

        raise ValueError("Expected int or length-2 tuple/list.")

    def _compute_flatten_size(
        self,
        image_height: int,
        image_width: int,
        final_channels: int,
    ) -> int:
        kh, kw = self.kernel_shape
        ph, pw = self.pool_size
        sh, sw = self.stride

        current_height = int(image_height)
        current_width = int(image_width)

        for layer_index, _ in enumerate(self.widths):
            conv_height = current_height + 2 * self.pad - kh + 1
            conv_width = current_width + 2 * self.pad - kw + 1

            if conv_height <= 0 or conv_width <= 0:
                raise ValueError(
                    f"Invalid convolution output shape at layer {layer_index + 1}: "
                    f"({conv_height}, {conv_width})."
                )

            pool_height = (conv_height - ph) // sh + 1
            pool_width = (conv_width - pw) // sw + 1

            if pool_height <= 0 or pool_width <= 0:
                raise ValueError(
                    f"Invalid pooling output shape after layer {layer_index + 1}: "
                    f"({pool_height}, {pool_width})."
                )

            current_height = pool_height
            current_width = pool_width

        return int(final_channels) * current_height * current_width

    def _image_to_tensor(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.detach().clone().to(dtype=torch.float32)
        else:
            tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.ndim == 3:
            expected_channels = 1 if len(self.image_inputsize) == 2 else int(self.image_inputsize[0])
            expected_spatial = tuple(int(v) for v in self.image_inputsize[-2:])

            if tuple(tensor.shape) == (expected_channels, *expected_spatial):
                tensor = tensor.unsqueeze(0)
            elif tuple(tensor.shape[1:]) == expected_spatial:
                tensor = tensor.unsqueeze(1)
            else:
                raise ValueError(f"Unsupported 3D image shape: {tuple(tensor.shape)}")
        elif tensor.ndim != 4:
            raise ValueError(f"Unsupported image shape: {tuple(tensor.shape)}")

        return tensor.to(self.device, dtype=torch.float32)

    def forward_features(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        x = self._image_to_tensor(image)

        for stage in self.conv_stages:
            x = stage(x)

        return torch.flatten(x, start_dim=1)

    @torch.no_grad()
    def collect_feature_maps(self, image: np.ndarray | torch.Tensor) -> list[np.ndarray]:
        self.eval()
        x = self._image_to_tensor(image)
        feature_maps: list[np.ndarray] = []

        for stage in self.conv_stages:
            x = stage(x)
            feature_maps.append(x.detach().cpu().numpy()[0].copy())

        return feature_maps

    def architecture_dict(self) -> dict:
        return {
            "image_inputsize": self.image_inputsize,
            "kernel_shape": self.kernel_shape,
            "widths": self.widths,
            "pool_size": self.pool_size,
            "stride": self.stride,
            "pad": self.pad,
            "flatten_size": self.flatten_size,
            "pool_every_layer": self.pool_every_layer,
            "device": str(self.device),
        }


class LinearSVMHead(nn.Module):
    """
    Linear multiclass SVM-style head.

    This class matches the saved head from feature_torch_svm_runner.py:
        LinearSVMHead.linear.weight
        LinearSVMHead.linear.bias
    """

    def __init__(self, input_features: int, output_classes: int):
        super().__init__()
        self.linear = nn.Linear(int(input_features), int(output_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TorchSVMDigitModel(nn.Module):
    """
    Full draw-time model:
        drawn image -> CNN conv feature maps -> flatten -> standardize -> SVM head

    The UI only needs predict(...) and collect_feature_maps(...), so this can be
    dropped into the same canvas app style as the normal CNN model.
    """

    def __init__(
        self,
        feature_model: ConvFeatureExtractorCNN,
        svm_head: LinearSVMHead,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
        device: str | torch.device = "auto",
    ):
        super().__init__()
        self.device = resolve_device(device)
        self.feature_model = feature_model.to(self.device)
        self.svm_head = svm_head.to(self.device)

        self.register_buffer(
            "feature_mean",
            feature_mean.detach().clone().to(self.device, dtype=torch.float32),
        )
        self.register_buffer(
            "feature_std",
            feature_std.detach().clone().to(self.device, dtype=torch.float32).clamp_min(1e-6),
        )

        self.eval()

    @torch.no_grad()
    def decision_scores(self, small_image: np.ndarray | torch.Tensor) -> torch.Tensor:
        self.eval()
        features = self.feature_model.forward_features(small_image).to(self.device)
        features = (features - self.feature_mean) / self.feature_std
        return self.svm_head(features)

    @torch.no_grad()
    def predict(self, small_image: np.ndarray | torch.Tensor) -> int:
        scores = self.decision_scores(small_image)
        return int(torch.argmax(scores, dim=1).item())

    @torch.no_grad()
    def predict_scores(self, small_image: np.ndarray | torch.Tensor) -> np.ndarray:
        scores = self.decision_scores(small_image)
        return scores.detach().cpu().numpy()[0]

    @torch.no_grad()
    def predict_proba(self, small_image: np.ndarray | torch.Tensor) -> np.ndarray:
        # This is not calibrated probability. It is just softmax over SVM scores,
        # useful for simple display/debugging if you add it later.
        scores = self.decision_scores(small_image)
        return torch.softmax(scores, dim=1).detach().cpu().numpy()[0]

    @torch.no_grad()
    def collect_feature_maps(self, small_image: np.ndarray | torch.Tensor) -> list[np.ndarray]:
        return self.feature_model.collect_feature_maps(small_image)

    def architecture_dict(self) -> dict:
        info = self.feature_model.architecture_dict()
        info.update(
            {
                "classifier": "Linear SVM-style head",
                "input_features": int(self.feature_mean.shape[1]),
                "output_classes": int(self.svm_head.linear.out_features),
            }
        )
        return info
