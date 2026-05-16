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


class TorchDigitCNN(nn.Module):
    """
    PyTorch version of the updated custom NumPy CNN architecture.

    Architecture:
        Conv2d -> ReLU -> MaxPool2d
        Conv2d -> ReLU -> MaxPool2d
        ...
        Flatten
        Linear -> ReLU
        Linear -> ReLU
        ...
        Linear logits

    This matches the updated NumPy CNN where every convolution stage is followed
    by max pooling.
    """

    def __init__(
        self,
        image_inputsize: tuple[int, int] | tuple[int, int, int] = (20, 20),
        kernel_shape: tuple[int, int] = (3, 3),
        widths: Iterable[int] = (32, 64),
        pool_size: tuple[int, int] = (2, 2),
        stride: tuple[int, int] = (2, 2),
        output_classes: int = 10,
        hidden_layerwidths: Iterable[int] = (128, 64),
        pad: int = 1,
        device: str | torch.device = "auto",
    ):
        super().__init__()

        self.image_inputsize = tuple(int(v) for v in image_inputsize)
        self.kernel_shape = self._normalize_pair(kernel_shape)
        self.widths = [int(w) for w in widths]
        self.pool_size = self._normalize_pair(pool_size)
        self.stride = self._normalize_pair(stride)
        self.output_classes = int(output_classes)
        self.hidden_layerwidths = [int(w) for w in hidden_layerwidths]
        self.pad = int(pad)
        self.device = resolve_device(device)

        # Compatibility flags for the UI/fallback feature extractor.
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

        if len(self.widths) == 0:
            raise ValueError("widths must contain at least one convolution width.")

        conv_layers: list[nn.Module] = []
        current_channels = int(input_channels)

        # Keep the name conv_stack so the loader can infer and load keys like:
        #   conv_stack.0.weight
        #   conv_stack.3.weight
        #   conv_stack.6.weight
        # Each stage is three modules: Conv, ReLU, Pool.
        for width in self.widths:
            conv_layers.append(
                nn.Conv2d(
                    in_channels=current_channels,
                    out_channels=int(width),
                    kernel_size=self.kernel_shape,
                    stride=1,
                    padding=self.pad,
                    bias=True,
                )
            )
            conv_layers.append(nn.ReLU())
            conv_layers.append(
                nn.MaxPool2d(
                    kernel_size=self.pool_size,
                    stride=self.stride,
                )
            )
            current_channels = int(width)

        self.conv_stack = nn.Sequential(*conv_layers)

        flatten_size = self._compute_flatten_size(
            image_height=int(image_height),
            image_width=int(image_width),
            final_channels=current_channels,
        )
        self.flatten_size = int(flatten_size)

        dense_layers: list[nn.Module] = []
        current_features = self.flatten_size

        for hidden_width in self.hidden_layerwidths:
            dense_layers.append(nn.Linear(current_features, int(hidden_width)))
            dense_layers.append(nn.ReLU())
            current_features = int(hidden_width)

        dense_layers.append(nn.Linear(current_features, self.output_classes))
        self.dense_stack = nn.Sequential(*dense_layers)

        self._initialize_like_numpy_model()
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

        # New architecture:
        #   conv -> pool
        #   conv -> pool
        #   ...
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
                    f"({pool_height}, {pool_width}). "
                    "You may have too many conv/pool stages for this image size."
                )

            current_height = pool_height
            current_width = pool_width

        return int(final_channels) * current_height * current_width

    def _initialize_like_numpy_model(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def conv_layers(self) -> list[nn.Conv2d]:
        return [m for m in self.conv_stack if isinstance(m, nn.Conv2d)]

    @property
    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.dense_stack if isinstance(m, nn.Linear)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept:
        #   (H, W)
        #   (B, H, W)
        #   (B, C, H, W)
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4:
            raise ValueError(
                f"Expected input with 2, 3, or 4 dimensions, got {tuple(x.shape)}"
            )

        x = x.to(self.device, dtype=torch.float32)
        x = self.conv_stack(x)
        x = torch.flatten(x, start_dim=1)
        logits = self.dense_stack(x)
        return logits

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

            # Single channel-first image: (C, H, W)
            if tuple(tensor.shape) == (expected_channels, *expected_spatial):
                tensor = tensor.unsqueeze(0)
            # Batch of grayscale images: (B, H, W)
            elif tuple(tensor.shape[1:]) == expected_spatial:
                tensor = tensor.unsqueeze(1)
            else:
                raise ValueError(f"Unsupported 3D image shape: {tuple(tensor.shape)}")
        elif tensor.ndim != 4:
            raise ValueError(f"Unsupported image shape: {tuple(tensor.shape)}")

        return tensor.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, small_image: np.ndarray | torch.Tensor) -> int:
        self.eval()
        x = self._image_to_tensor(small_image)
        logits = self.forward(x)
        return int(torch.argmax(logits, dim=1).item())

    @torch.no_grad()
    def predict_proba(self, small_image: np.ndarray | torch.Tensor) -> np.ndarray:
        self.eval()
        x = self._image_to_tensor(small_image)
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        return probs.detach().cpu().numpy()[0]

    @torch.no_grad()
    def collect_feature_maps(
        self,
        small_image: np.ndarray | torch.Tensor,
    ) -> list[np.ndarray]:
        """
        Return one channel-first array per conv stage, collected after the stage's
        max pool. With image_inputsize=(20, 20) and widths=[32, 64], this returns:
            layer 1: (32, 10, 10)
            layer 2: (64, 5, 5)
        """
        self.eval()
        x = self._image_to_tensor(small_image)
        feature_maps: list[np.ndarray] = []

        for module in self.conv_stack:
            x = module(x)
            if isinstance(module, nn.MaxPool2d):
                feature_maps.append(x.detach().cpu().numpy()[0].copy())

        return feature_maps

    def architecture_dict(self) -> dict:
        return {
            "image_inputsize": self.image_inputsize,
            "kernel_shape": self.kernel_shape,
            "widths": self.widths,
            "hidden_layerwidths": self.hidden_layerwidths,
            "pool_size": self.pool_size,
            "stride": self.stride,
            "output_classes": self.output_classes,
            "pad": self.pad,
            "flatten_size": self.flatten_size,
            "pool_every_layer": self.pool_every_layer,
            "device": str(self.device),
        }
