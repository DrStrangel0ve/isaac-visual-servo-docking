from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_to_chw_float(rgb: np.ndarray, image_size: int = 96) -> np.ndarray:
    """Convert an RGB/RGBA image to normalized CHW float32 data."""

    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {rgb.shape}")

    image = Image.fromarray(np.asarray(rgb[:, :, :3], dtype=np.uint8), mode="RGB")
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def red_mask_stats(rgb: np.ndarray) -> tuple[float, float]:
    """Return a classical fallback offset and area for the red target.

    This is used only as an explainable baseline and as a safety fallback if a
    model checkpoint has not been trained yet.
    """

    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 image, got shape {rgb.shape}")

    arr = np.asarray(rgb[:, :, :3], dtype=np.float32)
    red = arr[:, :, 0]
    green = arr[:, :, 1]
    blue = arr[:, :, 2]
    mask = (red > 90.0) & (red > green * 1.4) & (red > blue * 1.4)
    area = float(mask.mean())
    if area <= 0.0:
        return 0.0, 0.0

    x_coords = np.nonzero(mask)[1].astype(np.float32)
    center_x = float(x_coords.mean())
    width = max(1, rgb.shape[1] - 1)
    offset = (center_x / width) * 2.0 - 1.0
    return offset, area

