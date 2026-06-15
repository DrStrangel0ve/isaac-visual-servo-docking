from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visual_servo_docking.dataset import ManifestImageDataset  # noqa: E402
from visual_servo_docking.model import TargetOffsetNet, save_model  # noqa: E402
from visual_servo_docking.synthetic import SyntheticDockingDataset  # noqa: E402


class TorchDataset(Dataset):
    def __init__(self, base_dataset) -> None:
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = self.base_dataset[index]
        return torch.from_numpy(image), torch.from_numpy(label)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "target_offset_net.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.manifest is None:
        base_dataset = SyntheticDockingDataset(args.samples, image_size=args.image_size)
        print(f"Training from synthetic warm-start data: {args.samples} samples")
    else:
        base_dataset = ManifestImageDataset(args.manifest, image_size=args.image_size)
        print(f"Training from Isaac Sim manifest: {args.manifest}")

    dataset = TorchDataset(base_dataset)
    val_len = max(1, int(len(dataset) * 0.12))
    train_len = len(dataset) - val_len
    train_set, val_set = random_split(
        dataset,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TargetOffsetNet(image_size=args.image_size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for image, label in train_loader:
            image = image.to(args.device)
            label = label.to(args.device)
            pred = model(image)
            loss = compute_loss(pred, label, bce)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        val_loss, val_offset_mae = evaluate(model, val_loader, bce, args.device)
        print(
            "epoch "
            f"{epoch:02d} train_loss={np.mean(train_losses):.4f} "
            f"val_loss={val_loss:.4f} val_offset_mae={val_offset_mae:.3f}"
        )

    save_model(model, args.output)
    print(f"Saved checkpoint to {args.output}")


def compute_loss(pred: torch.Tensor, label: torch.Tensor, bce: nn.BCEWithLogitsLoss) -> torch.Tensor:
    visible = label[:, 1]
    offset_loss = (((pred[:, 0] - label[:, 0]) ** 2) * visible).sum()
    offset_loss = offset_loss / visible.sum().clamp_min(1.0)
    visibility_loss = bce(pred[:, 1], visible)
    area_loss = ((torch.sigmoid(pred[:, 2]) - label[:, 2]) ** 2).mean()
    return offset_loss + 0.35 * visibility_loss + 0.65 * area_loss


@torch.no_grad()
def evaluate(
    model: TargetOffsetNet,
    loader: DataLoader,
    bce: nn.BCEWithLogitsLoss,
    device: str,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    maes: list[float] = []
    for image, label in loader:
        image = image.to(device)
        label = label.to(device)
        pred = model(image)
        loss = compute_loss(pred, label, bce)
        visible = label[:, 1] > 0.5
        if visible.any():
            maes.append(float((pred[visible, 0] - label[visible, 0]).abs().mean().cpu()))
        losses.append(float(loss.cpu()))
    return float(np.mean(losses)), float(np.mean(maes) if maes else 0.0)


if __name__ == "__main__":
    main()
