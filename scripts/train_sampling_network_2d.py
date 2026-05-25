"""
Train a PyTorch CNN for 2D neural-guided RRT* sampling heatmaps.

This script assumes the teacher dataset has already been generated offline
into sharded NPZ files. It only loads dataset shards and trains the CNN.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

from python_motion_planning.path_planner.sample_search.nn_sampling_2d import (
    NeuralSamplingHeatmap2D,
    SamplingUNet2D,
)

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - depends on env
    raise ImportError(
        "PyTorch is required for scripts/train_sampling_network_2d.py. "
        "Install torch in your environment before running this script."
    ) from exc


class SamplingHeatmapDataset2D(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> None:
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.masks = masks.astype(np.float32)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.features[idx]),
            torch.from_numpy(self.targets[idx][None, ...]),
            torch.from_numpy(self.masks[idx][None, ...]),
        )


def _load_split_arrays(shard_paths: Sequence[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_parts: List[np.ndarray] = []
    target_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []

    for shard_path in shard_paths:
        with np.load(shard_path) as data:
            feature_parts.append(data["features"].astype(np.float32))
            target_parts.append(data["targets"].astype(np.float32))
            mask_parts.append(data["masks"].astype(np.float32))

    if not feature_parts:
        raise RuntimeError("No dataset shards were loaded.")

    return (
        np.concatenate(feature_parts, axis=0),
        np.concatenate(target_parts, axis=0),
        np.concatenate(mask_parts, axis=0),
    )


def load_dataset_split(dataset_root: Path, split_name: str) -> SamplingHeatmapDataset2D:
    split_dir = dataset_root / split_name
    shard_paths = sorted(split_dir.glob("shard-*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard files found under: {split_dir}")
    features, targets, masks = _load_split_arrays(shard_paths)
    return SamplingHeatmapDataset2D(features, targets, masks)


def masked_kl_div_loss(logits, target, mask):
    probs = torch.softmax(logits.view(logits.shape[0], -1), dim=1).view_as(logits)
    target = target / torch.clamp(target.sum(dim=(-2, -1), keepdim=True), min=1e-8)
    valid_probs = probs * mask
    valid_probs = valid_probs / torch.clamp(valid_probs.sum(dim=(-2, -1), keepdim=True), min=1e-8)
    loss = target * (torch.log(torch.clamp(target, min=1e-8)) - torch.log(torch.clamp(valid_probs, min=1e-8)))
    return loss.sum(dim=(-3, -2, -1)).mean()


def masked_mse_aux(logits, target, mask):
    probs = torch.softmax(logits.view(logits.shape[0], -1), dim=1).view_as(logits)
    diff = (probs - target) * mask
    return (diff * diff).sum(dim=(-3, -2, -1)).mean()


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for features, target, mask in loader:
            features = features.to(device)
            target = target.to(device)
            mask = mask.to(device)
            logits = model(features)
            loss = masked_kl_div_loss(logits, target, mask) + 0.25 * masked_mse_aux(logits, target, mask)
            total_loss += float(loss.item())
            total_batches += 1
    return total_loss / max(1, total_batches)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a PyTorch CNN for 2D sampling guidance.")
    p.add_argument(
        "--dataset-root",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "rrt2d_sampling_v1"),
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=24)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "models" / "rrt2d_sampling_cnn.pt"),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    train_set = load_dataset_split(dataset_root, "train")
    val_set = load_dataset_split(dataset_root, "val")
    if len(train_set) < 1 or len(val_set) < 1:
        raise RuntimeError("Both train and val splits must contain at least one sample.")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = SamplingUNet2D(
        in_channels=train_set.features.shape[1],
        base_channels=args.base_channels,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for features, target, mask in train_loader:
            features = features.to(args.device)
            target = target.to(args.device)
            mask = mask.to(args.device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = masked_kl_div_loss(logits, target, mask) + 0.25 * masked_mse_aux(logits, target, mask)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            batch_count += 1

        train_loss = running_loss / max(1, batch_count)
        val_loss = evaluate(model, val_loader, args.device)
        print(f"epoch {epoch:03d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_config": {
                "in_channels": int(train_set.features.shape[1]),
                "base_channels": args.base_channels,
            },
            "feature_names": list(NeuralSamplingHeatmap2D.FEATURE_NAMES),
            "best_val_loss": best_val,
            "training_args": vars(args),
            "dataset_root": str(dataset_root),
            "dataset_sizes": {"train": len(train_set), "val": len(val_set)},
        },
        out_path,
    )
    print(f"Saved CNN checkpoint to: {out_path}")
    print(f"Best validation loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
