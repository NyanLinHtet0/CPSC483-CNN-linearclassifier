import torch
import torch.nn as nn

from .utils import normalize_pair


class SameArchitectureCNN(nn.Module):
    """
    Same behavior as the single-file version:

        Conv -> ReLU -> MaxPool
        Conv -> ReLU -> MaxPool
        ...
        Flatten
        Dense -> ReLU
        Dense -> ReLU
        ...
        Dense logits

    The final layer returns raw logits. Use nn.CrossEntropyLoss, which applies
    log-softmax internally.
    """

    def __init__(
        self,
        image_inputsize=(20, 20),
        kernel_shape=(3, 3),
        widths=(32, 64),
        pool_size=(2, 2),
        stride=(2, 2),
        output_classes=10,
        hidden_layerwidths=(128, 64),
        pad=1,
    ):
        super().__init__()

        self.image_inputsize = tuple(image_inputsize)
        self.kernel_shape = normalize_pair(kernel_shape)
        self.widths = [int(w) for w in widths]
        self.pool_size = normalize_pair(pool_size)
        self.stride = normalize_pair(stride)
        self.output_classes = int(output_classes)
        self.hidden_layerwidths = [int(w) for w in hidden_layerwidths]
        self.pad = int(pad)

        input_channels, image_height, image_width = self._parse_input_shape()

        if len(self.widths) == 0:
            raise ValueError("widths must contain at least one convolution width.")

        self.conv_stages = self._build_conv_stages(input_channels)

        final_channels = self.widths[-1]
        self.flatten_size = self._compute_flatten_size(
            image_height=image_height,
            image_width=image_width,
            final_channels=final_channels,
        )

        self.dense_stack = self._build_dense_stack(self.flatten_size)
        self._initialize_like_numpy_model()

    def _parse_input_shape(self) -> tuple[int, int, int]:
        if len(self.image_inputsize) == 2:
            height, width = self.image_inputsize
            return 1, int(height), int(width)

        if len(self.image_inputsize) == 3:
            channels, height, width = self.image_inputsize
            return int(channels), int(height), int(width)

        raise ValueError("image_inputsize must be (H, W) or (C, H, W).")

    def _build_conv_stages(self, input_channels: int) -> nn.ModuleList:
        stages = []
        current_channels = input_channels

        for width in self.widths:
            stages.append(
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
                    nn.MaxPool2d(
                        kernel_size=self.pool_size,
                        stride=self.stride,
                    ),
                )
            )
            current_channels = int(width)

        return nn.ModuleList(stages)

    def _build_dense_stack(self, flatten_size: int) -> nn.Sequential:
        layers = []
        current_features = int(flatten_size)

        for hidden_width in self.hidden_layerwidths:
            layers.append(nn.Linear(current_features, int(hidden_width)))
            layers.append(nn.ReLU())
            current_features = int(hidden_width)

        layers.append(nn.Linear(current_features, self.output_classes))
        return nn.Sequential(*layers)

    def _compute_flatten_size(self, image_height: int, image_width: int, final_channels: int) -> int:
        kh, kw = self.kernel_shape
        ph, pw = self.pool_size
        sh, sw = self.stride

        current_height = int(image_height)
        current_width = int(image_width)

        # This keeps the current behavior: every conv stage is followed by pooling.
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

    def _initialize_like_numpy_model(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept either (B, H, W) or (B, C, H, W).
        if x.ndim == 3:
            x = x.unsqueeze(1)

        for stage in self.conv_stages:
            x = stage(x)

        x = torch.flatten(x, start_dim=1)
        return self.dense_stack(x)
