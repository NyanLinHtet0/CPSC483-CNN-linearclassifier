import sys

from digit_canvas_torch_pytorch.digit_canvas import (
    AppConfig,
    FeatureMapViewConfig,
    build_model,
    create_app,
    infer_model_config,
    run_digit_canvas_app,
    validate_parameter_file,
)

from digit_canvas_torch_pytorch.digit_canvas.app_runner import parse_draw_map_args


DEFAULT_PARAMETER_PATH = "training_runs/trained_pytorch_widths=[32,_64]_fc=[128,_64]_input(20,_20)_ysize=10_optimizer=sgd_momentum=0.9_lr=0.005_batch=1024_epoch=400/trained_pytorch_widths=[32,_64]_fc=[128,_64]_input(20,_20)_ysize=10_optimizer=sgd_momentum=0.9_lr=0.005_batch=1024_epoch=400.pt"
DEFAULT_IMAGE_INPUTSIZE = (20, 20)
DEFAULT_POOL_SIZE = (2, 2)
DEFAULT_STRIDE = (2, 2)
DEFAULT_DEVICE = "auto"  # "auto", "cuda", or "cpu"


def main(
    parameter_path: str = DEFAULT_PARAMETER_PATH,
    image_inputsize: tuple[int, int] = DEFAULT_IMAGE_INPUTSIZE,
    pool_size: tuple[int, int] = DEFAULT_POOL_SIZE,
    stride: tuple[int, int] = DEFAULT_STRIDE,
    device: str = DEFAULT_DEVICE,
    app_config: AppConfig | None = None,
    feature_map_config: FeatureMapViewConfig | None = None,
):
    show_maps, map_percent = parse_draw_map_args(sys.argv[1:])

    if app_config is None:
        app_config = AppConfig(
            show_feature_maps=show_maps,
        )
    else:
        app_config.show_feature_maps = show_maps

    if feature_map_config is None:
        feature_map_config = FeatureMapViewConfig(
            map_percent=map_percent,
        )
    else:
        feature_map_config.map_percent = map_percent

    validate_parameter_file(parameter_path)

    model_config = infer_model_config(
        parameter_path=parameter_path,
        image_inputsize=image_inputsize,
        pool_size=pool_size,
        stride=stride,
        device=device,
    )

    model = build_model(model_config)

    app = create_app(
        model=model,
        image_inputsize=model_config.image_inputsize,
        app_config=app_config,
        feature_map_config=feature_map_config,
    )

    run_digit_canvas_app(app)


if __name__ == "__main__":
    main()
