from dataclasses import dataclass
from typing import Sequence, Tuple


Shape2D = Tuple[int, int]


@dataclass(frozen=True)
class CNNConfig:
    image_inputsize: tuple[int, ...] = (20, 20)
    kernel_shape: Shape2D = (3, 3)
    widths: Sequence[int] = (32, 64)
    pool_size: Shape2D = (2, 2)
    stride: Shape2D = (2, 2)
    output_classes: int = 10
    hidden_layerwidths: Sequence[int] = (128, 64)
    pad: int = 1


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    learning_rate: float = 0.01
    batch_size: int = 1024
    seed: int = 3
    use_amp: bool = True
    num_workers: int = 0

    # Optimizer settings.
    # Change these from pytorch_cnn.py through TrainConfig.
    optimizer_name: str = "sgd"   # "sgd" or "adam"
    momentum: float = 0.0         # only used by SGD
    weight_decay: float = 0.0     # optional L2 regularization

    # Existing PyTorch checkpoint behavior.
    load_existing_weights: bool = False

    # Optional NumPy .npz parameter bridge.
    # If provided, this is checked and loaded before training.
    numpy_weight_path: str | None = None

    # NumPy-style run/report saving, but named PyTorch.
    results_dir: str = "training_runs"
    run_name: str | None = None
    save_initial_weights: bool = True
    save_epoch_weights: bool = True
    save_final_weights: bool = True
    save_metrics_json: bool = True

    plot_results: bool = True
