from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import rgb_to_chw_float


class ManifestImageDataset:
    """Dataset backed by a CSV created from Isaac Sim camera captures."""

    def __init__(self, manifest_path: str | Path, image_size: int = 96) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.image_size = int(image_size)
        with self.manifest_path.open("r", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"No rows found in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.rows[index]
        image_path = self.root / row["image_path"]
        image = Image.open(image_path).convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)
        label = np.array(
            [
                float(row["offset"]),
                float(row.get("visible", 1.0)),
                float(row.get("area_fraction", 0.0)),
            ],
            dtype=np.float32,
        )
        return rgb_to_chw_float(rgb, self.image_size), label

