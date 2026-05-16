from __future__ import annotations

import numpy as np


def predict_and_collect_feature_maps(model, small_image: np.ndarray):
    """
    Returns:
        pred: int
        feature_maps: list[np.ndarray]
            Each item is shaped like (channels, height, width).

    The SVM draw model exposes model.predict(...) and model.collect_feature_maps(...).
    Keeping this wrapper lets the UI stay model-agnostic.
    """
    pred = int(model.predict(small_image))

    try:
        feature_maps = collect_feature_maps(model, small_image)
    except Exception:
        feature_maps = []

    return pred, feature_maps


def collect_feature_maps(model, small_image: np.ndarray):
    if hasattr(model, "collect_feature_maps"):
        maps = model.collect_feature_maps(small_image)
        return [_ensure_channel_first_3d(item) for item in maps]

    return []


def _ensure_channel_first_3d(x):
    arr = np.asarray(x, dtype=np.float32)

    if arr.ndim == 2:
        return arr[np.newaxis, :, :]

    if arr.ndim == 3:
        return arr

    if arr.ndim == 4 and arr.shape[0] == 1:
        return arr[0]

    raise ValueError(f"Unsupported feature map shape: {arr.shape}")
