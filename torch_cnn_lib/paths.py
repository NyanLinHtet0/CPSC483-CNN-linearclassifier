from pathlib import Path
from typing import Sequence

from .utils import format_sequence, format_shape


def build_dataset_path(
    split: str,
    image_inputsize: Sequence[int],
    output_classes: int,
    root: str | Path = ".",
) -> Path:
    if len(image_inputsize) == 2:
        height, width = image_inputsize
    elif len(image_inputsize) == 3:
        _, height, width = image_inputsize
    else:
        raise ValueError("image_inputsize must be (H, W) or (C, H, W).")

    return Path(root) / f"{split}_{height}x{width}_dataset_ysize={output_classes}.npz"


def build_run_spec(
    widths: Sequence[int],
    hidden_layerwidths: Sequence[int],
    image_inputsize: Sequence[int],
    output_classes: int,
    run_name: str | None = None,
) -> str:
    if run_name is not None:
        return str(run_name).replace(" ", "_")

    return (
        f"widths={format_sequence(widths)}_"
        f"fc={format_sequence(hidden_layerwidths)}_"
        f"input{format_shape(image_inputsize)}_"
        f"ysize={int(output_classes)}"
    )


def build_weight_path(
    widths: Sequence[int],
    hidden_layerwidths: Sequence[int],
    image_inputsize: Sequence[int],
    output_classes: int,
    root: str | Path = ".",
    prefix: str = "trained_pytorch",
    suffix: str = ".pt",
) -> Path:
    name = (
        f"{prefix}_"
        f"{build_run_spec(widths, hidden_layerwidths, image_inputsize, output_classes)}"
        f"{suffix}"
    )
    return Path(root) / name


def prepare_pytorch_run_paths(
    results_dir: str | Path | None,
    widths: Sequence[int],
    hidden_layerwidths: Sequence[int],
    image_inputsize: Sequence[int],
    output_classes: int,
    run_name: str | None = None,
) -> dict[str, Path | str]:
    """
    PyTorch mirror of the NumPy run folder style:

        training_runs/
            trained_pytorch_widths=[32,64]_fc=[128,64]_input(20,20)_ysize=10/
                metrics.json
                run_pytorch_widths=[32,64]_fc=[128,64]_input(20,20)_ysize=10_init.pt
                run_pytorch_widths=[32,64]_fc=[128,64]_input(20,20)_ysize=10_epoch_001.pt
                ...
    """
    if results_dir is None:
        results_dir = "training_runs"

    run_spec = build_run_spec(
        widths=widths,
        hidden_layerwidths=hidden_layerwidths,
        image_inputsize=image_inputsize,
        output_classes=output_classes,
        run_name=run_name,
    )

    run_dir = Path(results_dir) / f"trained_pytorch_{run_spec}"
    epoch_file_stem = f"run_pytorch_{run_spec}"
    metrics_path = run_dir / "metrics.json"
    final_weights_path = run_dir / f"trained_pytorch_{run_spec}.pt"

    return {
        "run_spec": run_spec,
        "run_dir": run_dir,
        "weights_dir": run_dir,
        "metrics_path": metrics_path,
        "epoch_file_stem": epoch_file_stem,
        "final_weights_path": final_weights_path,
    }


def build_epoch_weight_path(
    output_dir: str | Path,
    file_stem: str,
    epoch_number: int | None = None,
    is_initial: bool = False,
) -> Path:
    output_dir = Path(output_dir)

    if is_initial:
        filename = f"{file_stem}_init.pt"
    else:
        if epoch_number is None:
            raise ValueError("epoch_number must be provided unless is_initial=True.")
        filename = f"{file_stem}_epoch_{int(epoch_number):03d}.pt"

    return output_dir / filename
