#!/usr/bin/env python3
"""Train the center-aware 12-channel PatchCNN3D."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    CHANNEL_NAMES, FEATURE_VERSION, NO_WIND_CHANNELS, N_CHANNELS, PatchCNN3D,
)


def augment_patch(patch, rng=None):
    """Rotate/reflect geometry and transform vector-valued channels consistently."""
    rng = rng or np.random
    patch = patch.copy()
    k = rng.randint(4)
    if k:
        patch = np.rot90(patch, k=k, axes=(1, 2)).copy()
        for _ in range(k):
            wx, wy = patch[2].copy(), patch[3].copy()
            gx, gy = patch[6].copy(), patch[7].copy()
            patch[2], patch[3] = -wy, wx
            patch[6], patch[7] = -gy, gx
    if rng.random() < 0.5:
        patch = patch[:, ::-1, :, :].copy()
        patch[2] *= -1
        patch[6] *= -1
    if rng.random() < 0.5:
        patch = patch[:, :, ::-1, :].copy()
        patch[3] *= -1
        patch[7] *= -1
    return patch


QUALITY_NAMES = ("neutral", "weak", "strong")


class SplitStats(NamedTuple):
    sample_count: int
    positive_count: int
    quality_counts: tuple[int, int, int]
    quality_positive_counts: tuple[int, int, int]


def inspect_split(paths: list[Path]) -> SplitStats:
    sample_count = positive_count = 0
    quality_counts = np.zeros(3, dtype=np.int64)
    quality_positive_counts = np.zeros(3, dtype=np.int64)
    for path in paths:
        with np.load(path) as data:
            labels = np.asarray(data["labels"], dtype=np.float32)
            sample_count += len(labels)
            positive_count += int(np.count_nonzero(labels > 0.5))
            if "quality_codes" in data.files:
                quality = np.asarray(data["quality_codes"], dtype=np.int8)
                if len(quality) != len(labels) or np.any((quality < 0) | (quality > 2)):
                    raise ValueError(f"Invalid quality_codes in {path}")
                for code in range(3):
                    mask = quality == code
                    quality_counts[code] += int(np.count_nonzero(mask))
                    quality_positive_counts[code] += int(
                        np.count_nonzero((labels > 0.5) & mask)
                    )
    return SplitStats(
        sample_count=sample_count,
        positive_count=positive_count,
        quality_counts=tuple(int(value) for value in quality_counts),
        quality_positive_counts=tuple(
            int(value) for value in quality_positive_counts
        ),
    )


def quality_keep_probabilities(
    counts: tuple[int, int, int], ratios: list[float] | None,
) -> tuple[float, float, float] | None:
    if ratios is None:
        return None
    target = np.asarray(ratios, dtype=float)
    if np.any(target < 0) or not np.isclose(target.sum(), 1.0):
        raise ValueError("--quality-ratios must be non-negative and sum to 1")
    available = np.asarray(counts, dtype=float)
    missing = (target > 0) & (available == 0)
    if np.any(missing):
        names = [QUALITY_NAMES[index] for index in np.flatnonzero(missing)]
        raise ValueError(f"Cannot balance missing quality classes: {names}")
    capacity = min(
        available[index] / target[index]
        for index in range(3) if target[index] > 0
    )
    desired = target * capacity
    probabilities = np.divide(
        desired, available, out=np.zeros_like(desired), where=available > 0
    )
    return tuple(float(value) for value in probabilities)


class StreamingShardDataset(IterableDataset):
    """Load one compressed shard at a time instead of retaining the split in RAM."""

    def __init__(
        self,
        paths: list[Path],
        augment: bool,
        shuffle: bool,
        seed: int,
        quality_keep: tuple[float, float, float] | None = None,
        masked_channels: tuple[int, ...] = (),
    ):
        super().__init__()
        if not paths:
            raise FileNotFoundError("No shard files were provided")
        self.paths = tuple(paths)
        self.augment = augment
        self.shuffle = shuffle
        self.seed = int(seed)
        self.quality_keep = quality_keep
        if any(index < 0 or index >= N_CHANNELS for index in masked_channels):
            raise ValueError("masked channel indices are out of range")
        self.masked_channels = tuple(sorted(set(masked_channels)))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        worker_count = worker.num_workers if worker is not None else 1
        rng = np.random.RandomState(
            (self.seed + self.epoch * 1_000_003 + worker_id * 97_409)
            % (2**32 - 1)
        )
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        paths = paths[worker_id::worker_count]
        for path in paths:
            with np.load(path) as data:
                features = np.asarray(data["features"], dtype=np.float32)
                labels = np.asarray(data["labels"], dtype=np.float32)
                if features.ndim != 5 or features.shape[1] != N_CHANNELS:
                    raise ValueError(
                        f"{path} has feature shape {features.shape}; "
                        f"expected (N, {N_CHANNELS}, P, P, P)"
                    )
                indices = np.arange(len(labels))
                if self.quality_keep is not None:
                    if "quality_codes" not in data.files:
                        raise KeyError(
                            f"{path} lacks quality_codes required for balancing"
                        )
                    quality = np.asarray(data["quality_codes"], dtype=np.int8)
                    probabilities = np.asarray(self.quality_keep)[quality]
                    indices = indices[rng.random(len(indices)) < probabilities]
                if self.shuffle:
                    rng.shuffle(indices)
                for index in indices:
                    patch = features[index]
                    if self.augment:
                        patch = augment_patch(patch, rng)
                    elif self.masked_channels:
                        patch = patch.copy()
                    if self.masked_channels:
                        patch[list(self.masked_channels)] = 0.0
                    yield (
                        torch.from_numpy(patch),
                        torch.tensor(labels[index], dtype=torch.float32),
                    )


def ranking_loss(logits, labels):
    positives, negatives = logits[labels > 0.5], logits[labels <= 0.5]
    if not len(positives) or not len(negatives):
        return logits.new_zeros(())
    return F.softplus(-(positives[:, None] - negatives[None, :])).mean()


def binary_metrics(labels, scores):
    order = np.argsort(scores)[::-1]
    sorted_labels = labels[order]
    positives = max(1, int(labels.sum()))
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, 1)
    pr_auc = float(np.sum(precision * np.diff(np.concatenate(([0.0], recall)))))
    try:
        from sklearn.metrics import roc_auc_score
        roc_auc = float(roc_auc_score(labels, scores))
    except Exception:
        positive_scores, negative_scores = scores[labels == 1], scores[labels == 0]
        roc_auc = float(np.mean(positive_scores[:, None] > negative_scores[None, :]))
    predictions = scores >= 0.5
    accuracy = float(np.mean(predictions == labels))
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, 11)
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (scores >= lower) & (scores < upper if upper < 1.0 else scores <= upper)
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(scores[mask].mean()) - float(labels[mask].mean()))
    return roc_auc, pr_auc, accuracy, ece


def expected_label_counts(
    stats: SplitStats,
    keep: tuple[float, float, float] | None,
) -> tuple[float, float]:
    if keep is None:
        return float(stats.positive_count), float(
            stats.sample_count - stats.positive_count
        )
    positive = sum(
        stats.quality_positive_counts[index] * keep[index]
        for index in range(3)
    )
    total = sum(
        stats.quality_counts[index] * keep[index] for index in range(3)
    )
    return positive, total - positive


def parse_args():
    parser = argparse.ArgumentParser(description="Train 12-channel PatchCNN3D.")
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("-o", "--output", default="models/patch_cnn_3d_12ch.pt")
    parser.add_argument("-e", "--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=0.20)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument(
        "--quality-ratios",
        nargs=3,
        type=float,
        metavar=("NEUTRAL", "WEAK", "STRONG"),
        help="训练epoch中的目标质量比例；通过轮换下采样实现",
    )
    parser.add_argument(
        "--loader-workers",
        type=int,
        default=0,
        help="Shard加载进程数；16GB内存建议0，最多1",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--no-wind-channels",
        action="store_true",
        help=(
            "Ablation: zero wind_x, wind_y, wind_z, and wind_goal_alignment "
            "during both training and validation while retaining the 12-channel architecture."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.loader_workers < 0:
        raise ValueError("--loader-workers cannot be negative")
    if args.batch_size <= 0 or args.log_every < 0:
        raise ValueError("--batch-size must be positive and --log-every non-negative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = Path(args.dataset)
    feature_config = json.loads((root / "extract_config.json").read_text(encoding="utf-8"))
    if feature_config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Dataset feature version is incompatible with this trainer.")
    if tuple(feature_config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Dataset channel order is incompatible with this trainer.")
    patch_size = int(feature_config["patch_size"])
    masked_channel_names = NO_WIND_CHANNELS if args.no_wind_channels else ()
    masked_channel_indices = tuple(
        CHANNEL_NAMES.index(name) for name in masked_channel_names
    )
    train_paths = sorted((root / "train").glob("shard-*.npz"))
    val_paths = sorted((root / "val").glob("shard-*.npz"))
    if not train_paths or not val_paths:
        raise FileNotFoundError("Both train and val shard directories are required")
    train_stats = inspect_split(train_paths)
    val_stats = inspect_split(val_paths)
    quality_keep = quality_keep_probabilities(
        train_stats.quality_counts, args.quality_ratios
    )
    n_pos, n_neg = expected_label_counts(train_stats, quality_keep)
    pos_weight = torch.tensor(n_neg / max(1, n_pos), dtype=torch.float32)
    train_set = StreamingShardDataset(
        train_paths,
        augment=not args.no_augment,
        shuffle=True,
        seed=args.seed,
        quality_keep=quality_keep,
        masked_channels=masked_channel_indices,
    )
    val_set = StreamingShardDataset(
        val_paths,
        augment=False,
        shuffle=False,
        seed=args.seed,
        masked_channels=masked_channel_indices,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.loader_workers,
        "pin_memory": bool(torch.cuda.is_available()),
    }
    if args.loader_workers > 0:
        loader_options["prefetch_factor"] = 1
    train_loader = DataLoader(train_set, **loader_options)
    val_loader = DataLoader(val_set, **loader_options)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    device = torch.device(device_name)
    expected_train_samples = int(round(n_pos + n_neg))
    print(
        f"streaming shards: train={len(train_paths)} ({train_stats.sample_count} samples), "
        f"val={len(val_paths)} ({val_stats.sample_count} samples), device={device}"
    )
    if masked_channel_names:
        print("ablation masked channels: " + ", ".join(masked_channel_names))
    if quality_keep is not None:
        print(
            "quality balancing: "
            f"target={dict(zip(QUALITY_NAMES, args.quality_ratios, strict=True))}, "
            f"keep_prob={dict(zip(QUALITY_NAMES, quality_keep, strict=True))}, "
            f"expected_train_samples/epoch={expected_train_samples}"
        )
    model = PatchCNN3D(N_CHANNELS, patch_size).to(device)
    pos_weight = pos_weight.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0
    stale = 0

    for epoch in range(1, args.epochs + 1):
        train_set.set_epoch(epoch)
        model.train()
        train_loss = 0.0
        train_batches = 0
        for train_batches, (features, labels) in enumerate(train_loader, 1):
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features).squeeze(1)
            bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            loss = bce + args.ranking_weight * ranking_loss(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            if args.log_every and train_batches % args.log_every == 0:
                print(
                    f"epoch={epoch:03d} batch={train_batches:05d} "
                    f"train_loss={train_loss / train_batches:.4f}",
                    flush=True,
                )
        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_batches = 0
        scores = []
        labels_all = []
        with torch.inference_mode():
            for val_batches, (features, labels) in enumerate(val_loader, 1):
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(features).squeeze(1)
                val_loss += float(F.binary_cross_entropy_with_logits(logits, labels).item())
                scores.extend(torch.sigmoid(logits).cpu().numpy())
                labels_all.extend(labels.cpu().numpy())
        scores = np.asarray(scores)
        labels_array = np.asarray(labels_all)
        roc_auc, pr_auc, accuracy, ece = binary_metrics(labels_array, scores)
        print(
            f"epoch={epoch:03d} train_loss={train_loss/max(1,train_batches):.4f} "
            f"val_loss={val_loss/max(1,val_batches):.4f} ROC-AUC={roc_auc:.4f} "
            f"PR-AUC={pr_auc:.4f} accuracy={accuracy:.4f} ECE={ece:.4f}"
        )
        if pr_auc > best_pr_auc + 1e-5:
            best_pr_auc = pr_auc
            stale = 0
            checkpoint = {
                "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "model_config": {
                    "feature_version": FEATURE_VERSION,
                    "channel_names": list(CHANNEL_NAMES), "in_channels": N_CHANNELS,
                    "patch_size": patch_size,
                    "wind_reference_speed": float(feature_config["wind_reference_speed"]),
                    "architecture": "center_context_patchcnn3d_v1",
                    "masked_channels": list(masked_channel_names),
                },
                "training_config": vars(args), "best_epoch": epoch,
                "best_val_pr_auc": pr_auc, "best_val_roc_auc": roc_auc,
                "best_val_ece": ece,
            }
            torch.save(checkpoint, output)
            print(f"  saved new best checkpoint: {output}")
        else:
            stale += 1
            if stale >= args.early_stop:
                print(f"early stopping after {stale} stale epoch(s)")
                break
    if best_pr_auc < 0 or not output.is_file():
        raise RuntimeError("Training did not produce a checkpoint.")
    print(f"Saved {output}; best validation PR-AUC={best_pr_auc:.4f}")


if __name__ == "__main__":
    main()
