from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .preprocess import rgb_to_chw_float


@dataclass(frozen=True)
class SyntheticSample:
    image: np.ndarray
    offset: float
    visible: float
    area_fraction: float


class SyntheticDockingDataset:
    """Generate simple randomized images for fast model warm-starting."""

    def __init__(self, length: int, image_size: int = 96, seed: int = 7) -> None:
        self.length = int(length)
        self.image_size = int(image_size)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        sample = self.render(index)
        label = np.array([sample.offset, sample.visible, sample.area_fraction], dtype=np.float32)
        return rgb_to_chw_float(sample.image, self.image_size), label

    def render(self, index: int) -> SyntheticSample:
        rng = np.random.default_rng(self.seed + index)
        width = self.image_size
        height = self.image_size
        bg = rng.integers(20, 95, size=(height, width, 3), dtype=np.uint8)
        bg = _add_floor_lines(bg, rng)

        visible = float(rng.random() > 0.08)
        if not visible:
            return SyntheticSample(bg, offset=0.0, visible=0.0, area_fraction=0.0)

        center_x = int(rng.integers(width * 0.12, width * 0.88))
        center_y = int(rng.integers(height * 0.35, height * 0.78))
        box_w = int(rng.integers(width * 0.10, width * 0.23))
        box_h = int(rng.integers(height * 0.10, height * 0.25))

        image = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(image)
        x0 = max(0, center_x - box_w // 2)
        y0 = max(0, center_y - box_h // 2)
        x1 = min(width - 1, center_x + box_w // 2)
        y1 = min(height - 1, center_y + box_h // 2)
        red = int(rng.integers(180, 255))
        draw.rounded_rectangle((x0, y0, x1, y1), radius=2, fill=(red, 30, 25))

        arr = np.asarray(image, dtype=np.uint8)
        noise = rng.normal(0.0, 4.0, size=arr.shape)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        offset = (center_x / (width - 1)) * 2.0 - 1.0
        area_fraction = ((x1 - x0 + 1) * (y1 - y0 + 1)) / float(width * height)
        return SyntheticSample(arr, float(offset), 1.0, float(area_fraction))


def _add_floor_lines(bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    image = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line_color = tuple(int(v) for v in rng.integers(70, 130, size=3))
    for y in range(0, height, max(8, height // 8)):
        draw.line((0, y, width, y + int(rng.integers(-2, 3))), fill=line_color, width=1)
    for x in range(0, width, max(12, width // 7)):
        draw.line((x, 0, x + int(rng.integers(-2, 3)), height), fill=line_color, width=1)
    return np.asarray(image, dtype=np.uint8)

