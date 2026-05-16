from dataclasses import dataclass


@dataclass
class SVMModelConfig:
    """
    Configuration for the draw-time CNN-featuremaps + SVM-head model.

    The SVM checkpoint produced by feature_torch_svm_runner.py already saves most
    of this information under checkpoint["config"]. The only path that often needs
    manual correction is cnn_checkpoint_path, because the saved path may be relative.
    """
    svm_checkpoint_path: str
    cnn_checkpoint_path: str | None = None

    image_inputsize: tuple[int, int] = (20, 20)
    kernel_shape: tuple[int, int] = (3, 3)
    widths: list[int] | tuple[int, ...] = (32, 64)
    pool_size: tuple[int, int] = (2, 2)
    stride: tuple[int, int] = (2, 2)
    output_classes: int = 10
    pad: int = 1
    device: str = "auto"


@dataclass
class AppConfig:
    canvas_size: int = 280
    brush_radius: int = 12
    window_size: tuple[int, int] = (1920, 1080)
    left_panel_min_width: int = 420
    right_panel_min_width: int = 1000

    # False means normal draw.py call does not build or render the map panel.
    # Set True when running: python draw_torch_svm.py maps
    show_feature_maps: bool = False


@dataclass
class FeatureMapViewConfig:
    panel_width: int = 1200
    panel_height: int = 950
    map_scale: int = 10
    map_padding: int = 12
    section_padding: int = 24
    max_columns: int | None = None

    # None means show every map. A value like 50 means show floor(50% of maps)
    # from each convolution layer, selected randomly.
    map_percent: float | None = None

    # Leave as None for fresh random selection each run. Set an int for repeatable
    # random selections while testing.
    random_seed: int | None = None
