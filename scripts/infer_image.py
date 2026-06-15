from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visual_servo_docking.model import load_model  # noqa: E402
from visual_servo_docking.preprocess import red_mask_stats, rgb_to_chw_float  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "target_offset_net.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    model = load_model(args.checkpoint, args.device)
    tensor = torch.from_numpy(rgb_to_chw_float(rgb, model.image_size)).unsqueeze(0).to(args.device)
    with torch.no_grad():
        pred = model(tensor)[0].detach().cpu()

    offset = float(pred[0])
    visibility = float(torch.sigmoid(pred[1]))
    area = float(torch.sigmoid(pred[2]))
    baseline_offset, baseline_area = red_mask_stats(rgb)
    print(
        f"model offset={offset:.3f} visibility={visibility:.3f} area={area:.3f} | "
        f"red-mask offset={baseline_offset:.3f} area={baseline_area:.3f}"
    )


if __name__ == "__main__":
    main()
