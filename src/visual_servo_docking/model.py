from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TargetOffsetNet(nn.Module):
    """Small CNN that predicts target offset, visibility, and image area."""

    def __init__(self, image_size: int = 96) -> None:
        super().__init__()
        self.image_size = image_size
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.features(image))
        offset = torch.tanh(raw[:, 0:1])
        visibility_logit = raw[:, 1:2]
        area_logit = raw[:, 2:3]
        return torch.cat([offset, visibility_logit, area_logit], dim=1)


def load_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> TargetOffsetNet:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    image_size = int(checkpoint.get("image_size", 96))
    model = TargetOffsetNet(image_size=image_size).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def save_model(model: TargetOffsetNet, checkpoint_path: str | Path) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "image_size": model.image_size,
        },
        checkpoint_path,
    )

