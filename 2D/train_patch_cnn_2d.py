"""Train the strictly versioned 8-channel 2D PatchCNN on NPZ shards."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time

import numpy as np

from planning_common_2d import save_json

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (
    CHANNEL_NAMES,
    FEATURE_VERSION,
    N_CHANNELS,
    PatchCNN2D,
)


@dataclass(frozen=True)
class SplitStats:
    sample_count: int
    positive_count: int


def scan_shards(paths: list[Path], split_name: str = "split", log_every: int = 50) -> SplitStats:
    if not paths:
        raise FileNotFoundError("No shard files were provided.")
    sample_count = positive_count = 0
    print(f"Indexing {split_name}: {len(paths)} shard(s)...", flush=True)
    for index, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as data:
            labels = np.asarray(data["labels"], dtype=np.float32)
        sample_count += len(labels)
        positive_count += int(np.count_nonzero(labels > 0.5))
        if log_every > 0 and (index % log_every == 0 or index == len(paths)):
            print(
                f"  {split_name}: {index}/{len(paths)} shards, "
                f"{sample_count:,} samples",
                flush=True,
            )
    return SplitStats(sample_count, positive_count)


class StreamingShardDataset(IterableDataset):
    """Shuffle by shard and load each compressed NPZ exactly once per epoch."""

    def __init__(
        self,
        paths: list[Path],
        shuffle: bool,
        seed: int,
        stats: SplitStats | None = None,
    ):
        super().__init__()
        if not paths:
            raise FileNotFoundError("No shard files were provided.")
        self.paths = tuple(paths)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.stats = stats or scan_shards(paths, log_every=0)
        self.epoch = 0

    def __len__(self):
        return self.stats.sample_count

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        worker_count = worker.num_workers if worker is not None else 1
        rng = np.random.default_rng(
            self.seed + self.epoch * 1_000_003 + worker_id * 97_409
        )
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        paths = paths[worker_id::worker_count]
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                features = np.asarray(data["features"], dtype=np.float32)
                labels = np.asarray(data["labels"], dtype=np.float32)
            if features.ndim != 4 or features.shape[1] != N_CHANNELS:
                raise ValueError(
                    f"{path} has feature shape {features.shape}; "
                    f"expected (N, {N_CHANNELS}, P, P)."
                )
            if len(features) != len(labels):
                raise ValueError(f"{path} has mismatched features and labels.")
            indices = np.arange(len(labels))
            if self.shuffle:
                rng.shuffle(indices)
            for index in indices:
                yield (
                    torch.from_numpy(features[index]),
                    torch.tensor(labels[index], dtype=torch.float32),
                )


def binary_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "accuracy": float("nan")}
    order = np.argsort(scores)[::-1]
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels)
    precision = true_positives / np.arange(1, len(labels) + 1)
    pr_auc = float(precision[sorted_labels == 1].mean())
    ascending = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[ascending] = np.arange(1, len(scores) + 1)
    roc_auc = float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    accuracy = float(((scores >= 0.5) == labels).mean())
    return {"pr_auc": pr_auc, "roc_auc": roc_auc, "accuracy": accuracy}


def evaluate_model(
    model, loader, device, log_every: int = 0, prefix: str = "validation"
) -> tuple[float, dict[str, float]]:
    model.eval()
    losses, labels, scores = [], [], []
    processed = 0
    criterion = torch.nn.BCEWithLogitsLoss()
    with torch.inference_mode():
        for batch_index, (features, target) in enumerate(loader, 1):
            features = features.to(device, non_blocking=True)
            target = target.float().to(device, non_blocking=True)
            logits = model(features).squeeze(-1)
            losses.append(float(criterion(logits, target).item()) * len(target))
            labels.append(target.cpu().numpy())
            scores.append(torch.sigmoid(logits).cpu().numpy())
            processed += len(target)
            if log_every > 0 and batch_index % log_every == 0:
                print(
                    f"  {prefix}: batch {batch_index}, "
                    f"samples={processed:,}",
                    flush=True,
                )
    if not labels:
        raise RuntimeError(f"{prefix} loader produced no samples.")
    all_labels, all_scores = np.concatenate(labels), np.concatenate(scores)
    return sum(losses) / len(all_labels), binary_metrics(all_labels, all_scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Validate/index shards and print sample statistics without training.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.loader_workers < 0 or args.log_every < 0:
        raise ValueError("--loader-workers and --log-every must be non-negative.")
    if args.epochs < 1 and not args.scan_only:
        raise ValueError("--epochs must be at least 1 unless --scan-only is used.")
    print("Starting 2D PatchCNN training...", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    print(f"Device: {device}; PyTorch: {torch.__version__}", flush=True)
    root = Path(args.dataset)
    print(f"Dataset: {root.resolve()}", flush=True)
    config = json.loads((root / "feature_config.json").read_text(encoding="utf-8"))
    if config.get("feature_version") != FEATURE_VERSION or tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Dataset feature contract is incompatible with this trainer.")
    train_paths = sorted((root / "train").glob("shard-*.npz"))
    val_paths = sorted((root / "val").glob("shard-*.npz"))
    if not train_paths or not val_paths:
        raise FileNotFoundError("Geometry-disjoint train and val shards are both required.")
    train_stats = scan_shards(train_paths, "train")
    val_stats = scan_shards(val_paths, "val")
    if args.scan_only:
        print(
            f"Scan complete: train={train_stats.sample_count:,} "
            f"(positive={train_stats.positive_count:,}), "
            f"val={val_stats.sample_count:,} "
            f"(positive={val_stats.positive_count:,}).",
            flush=True,
        )
        return
    train_dataset = StreamingShardDataset(
        train_paths, shuffle=True, seed=args.seed, stats=train_stats
    )
    val_dataset = StreamingShardDataset(
        val_paths, shuffle=False, seed=args.seed, stats=val_stats
    )
    pin_memory = str(device).startswith("cuda")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.loader_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.loader_workers,
        pin_memory=pin_memory,
    )
    model = PatchCNN2D(N_CHANNELS, int(config["patch_size"])).to(device)
    positive_count = max(1, train_stats.positive_count)
    negative_count = train_stats.sample_count - positive_count
    pos_weight = torch.tensor([negative_count / positive_count], device=device)
    print(
        f"Samples: train={train_stats.sample_count:,} "
        f"(positive={train_stats.positive_count:,}), val={val_stats.sample_count:,}; "
        f"pos_weight={float(pos_weight.item()):.3f}",
        flush=True,
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -np.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        processed = 0
        epoch_started = time.perf_counter()
        print(f"Epoch {epoch}/{args.epochs}: training...", flush=True)
        for batch_index, (features, target) in enumerate(train_loader, 1):
            features = features.to(device, non_blocking=True)
            target = target.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features).squeeze(-1), target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(target)
            processed += len(target)
            if args.log_every > 0 and batch_index % args.log_every == 0:
                elapsed = max(time.perf_counter() - epoch_started, 1e-9)
                print(
                    f"  train: batch={batch_index}, samples={processed:,}/"
                    f"{train_stats.sample_count:,}, loss={total_loss / processed:.5f}, "
                    f"rate={processed / elapsed:.1f} samples/s",
                    flush=True,
                )
        print(f"Epoch {epoch}/{args.epochs}: validating...", flush=True)
        val_loss, metrics = evaluate_model(
            model, val_loader, device, args.log_every, "val"
        )
        train_loss = total_loss / len(train_dataset)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics}
        history.append(record)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"PR-AUC={metrics['pr_auc']:.5f} ROC-AUC={metrics['roc_auc']:.5f}",
            flush=True,
        )
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            torch.save({
                "state_dict": model.state_dict(),
                "model_config": {
                    "feature_version": FEATURE_VERSION,
                    "channel_names": list(CHANNEL_NAMES),
                    "in_channels": N_CHANNELS,
                    "patch_size": int(config["patch_size"]),
                    "wind_reference_speed": float(config["wind_reference_speed"]),
                    "masked_channels": [],
                },
                "best_epoch": epoch,
                "best_val_pr_auc": float(best_pr_auc),
                "best_val_roc_auc": float(metrics["roc_auc"]),
                "seed": args.seed,
            }, output)
            print(f"  saved checkpoint: {output}", flush=True)
    save_json(output.with_suffix(".history.json"), {"history": history, "best_val_pr_auc": float(best_pr_auc)})


# Backward-compatible name used by the evaluation script.
ShardDataset = StreamingShardDataset


if __name__ == "__main__":
    main()
