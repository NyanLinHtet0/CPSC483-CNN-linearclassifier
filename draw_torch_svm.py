"""
draw_torch_svm.py

Interactive digit canvas for:
    frozen CNN feature maps -> standardized flattened features -> PyTorch SVM-style head

Expected files:
    1. SVM checkpoint saved by feature_torch_svm_runner.py:
       training_runs/torch_svm_from_Featuremaps_generator/torch_svm_head.pt

    2. CNN feature-generator checkpoint used to train that SVM:
       Featuremaps_generator.pt

Usage:
    python draw_torch_svm.py
    python draw_torch_svm.py maps
    python draw_torch_svm.py maps 50
"""

from __future__ import annotations

import sys

from digit_canvas_torch_svm import (
    AppConfig,
    FeatureMapViewConfig,
    build_model,
    create_app,
    infer_model_config,
    parse_draw_map_args,
    run_digit_canvas_app,
)


# Change this to the SVM head produced by feature_torch_svm_runner.py.
DEFAULT_SVM_CHECKPOINT_PATH = "training_runs/torch_svm_from_Featuremaps_generator/torch_svm_head.pt"

# Set this if the CNN path saved inside torch_svm_head.pt is not found.
# Usually this is the same CHECKPOINT_PATH you used in feature_torch_svm_runner.py.
# Example:
# DEFAULT_CNN_CHECKPOINT_PATH = "Featuremaps_generator.pt"
DEFAULT_CNN_CHECKPOINT_PATH = None


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv

    show_maps, map_percent = parse_draw_map_args(argv)

    model_config = infer_model_config(
        svm_checkpoint_path=DEFAULT_SVM_CHECKPOINT_PATH,
        cnn_checkpoint_path=DEFAULT_CNN_CHECKPOINT_PATH,
        device="auto",
    )

    model = build_model(model_config)

    app_config = AppConfig(show_feature_maps=show_maps)
    feature_map_config = FeatureMapViewConfig(map_percent=map_percent)

    app = create_app(
        model=model,
        image_inputsize=model_config.image_inputsize,
        app_config=app_config,
        feature_map_config=feature_map_config,
    )
    run_digit_canvas_app(app)


if __name__ == "__main__":
    main()
