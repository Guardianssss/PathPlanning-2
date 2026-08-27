#!/usr/bin/env python3
"""Train a matched full/no-wind V5A-0 prefilter on grouped multitask shards."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from train_patch_cnn_3d import augment_patch, binary_metrics  # noqa: E402
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    ARCHITECTURE_NAMES, CHANNEL_NAMES, FEATURE_VERSION, NO_WIND_CHANNELS, N_CHANNELS,
    build_patch_cnn_3d,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


GROUP_ARRAYS = (
    "features", "labels", "quality_codes", "group_ids", "scenario_ids",
    "ranking_targets", "feasibility_targets", "energy_targets",
    "energy_masks", "progress_targets",
)
HISTORY_FIELDS = (
    "epoch", "train_loss", "train_binary_loss", "train_listwise_loss",
    "train_feasibility_loss", "train_energy_loss", "train_progress_loss",
    "val_loss", "val_pr_auc", "val_roc_auc", "val_accuracy", "val_ece",
    "val_group_top1", "val_group_ndcg", "val_energy_mae",
    "val_offline_score", "learning_rate", "epoch_seconds", "train_batches",
    "val_batches", "samples_per_second", "peak_cuda_memory_gib",
)


def file_fingerprint(config_path: Path, paths: dict[str, list[Path]], extra=()) -> str:
    digest = hashlib.sha256(config_path.read_bytes())
    for split in sorted(paths):
        for path in paths[split]:
            stat = path.stat()
            digest.update(f"{split}/{path.name}:{stat.st_size}".encode())
    for path in extra:
        if path:
            path = Path(path)
            digest.update(path.read_bytes())
    return digest.hexdigest()


def inspect_quality(paths, group_size):
    counts = np.zeros(3, dtype=np.int64)
    for path in paths:
        with np.load(path) as data:
            quality = np.asarray(data["quality_codes"], dtype=np.int8)
            if len(quality) % group_size:
                raise ValueError(f"{path} splits a candidate group")
            first = quality.reshape(-1, group_size)[:, 0]
            counts += np.bincount(first, minlength=3)[:3]
    return counts


def quality_keep_probabilities(counts, ratios):
    if ratios is None:
        return None
    ratios = np.asarray(ratios, dtype=float)
    if np.any(ratios < 0) or not np.isclose(ratios.sum(), 1.0):
        raise ValueError("--quality-ratios must be non-negative and sum to one")
    if np.any((ratios > 0) & (counts == 0)):
        raise ValueError("Requested quality balancing includes an absent class")
    capacity = min(counts[index] / ratios[index] for index in range(3) if ratios[index] > 0)
    desired = ratios * capacity
    return np.divide(desired, counts, out=np.zeros(3), where=counts > 0)


class GroupedShardDataset(IterableDataset):
    def __init__(
        self, paths, group_size, seed, augment=False, shuffle=False,
        quality_keep=None, hard_group_ids=(), hard_replay_factor=1,
    ):
        self.paths = tuple(paths)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.shuffle = bool(shuffle)
        self.quality_keep = quality_keep
        self.hard_group_ids = frozenset(int(value) for value in hard_group_ids)
        self.hard_replay_factor = int(hard_replay_factor)
        self._epoch = mp.Value("q", 0)

    def set_epoch(self, epoch):
        self._epoch.value = int(epoch)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        rng = np.random.RandomState(
            (self.seed + self._epoch.value * 1_000_003 + worker_id * 97_409) % (2**32 - 1)
        )
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        for path in paths[worker_id::worker_count]:
            with np.load(path) as data:
                arrays = {name: np.asarray(data[name]) for name in GROUP_ARRAYS}
            count = len(arrays["labels"])
            if count % self.group_size:
                raise ValueError(f"{path} splits a candidate group")
            groups = count // self.group_size
            indices = np.arange(groups)
            if self.quality_keep is not None:
                quality = arrays["quality_codes"].reshape(groups, self.group_size)[:, 0]
                indices = indices[rng.random(groups) < self.quality_keep[quality]]
            if self.shuffle:
                rng.shuffle(indices)
            for group_index in indices:
                sl = slice(group_index * self.group_size, (group_index + 1) * self.group_size)
                item = {name: values[sl].copy() for name, values in arrays.items()}
                repeats = self.hard_replay_factor if int(item["group_ids"][0]) in self.hard_group_ids else 1
                for _ in range(repeats):
                    repeated = dict(item)
                    if self.augment:
                        repeated["features"] = np.stack([
                            augment_patch(patch, rng) for patch in item["features"]
                        ])
                    yield {
                        name: torch.from_numpy(value) for name, value in repeated.items()
                    }


class GroupedShardBatchDataset(IterableDataset):
    """Yield pre-batched groups to avoid one Python/IPC operation per group."""

    def __init__(
        self, paths, group_size, batch_groups, seed, shuffle=False,
        quality_keep=None, hard_group_ids=(), hard_replay_factor=1,
    ):
        self.paths = tuple(paths)
        self.group_size = int(group_size)
        self.batch_groups = int(batch_groups)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.quality_keep = quality_keep
        self.hard_group_ids = frozenset(int(value) for value in hard_group_ids)
        self.hard_replay_factor = int(hard_replay_factor)
        self._epoch = mp.Value("q", 0)

    def set_epoch(self, epoch):
        self._epoch.value = int(epoch)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        rng = np.random.RandomState(
            (self.seed + self._epoch.value * 1_000_003 + worker_id * 97_409)
            % (2**32 - 1)
        )
        paths = list(self.paths)
        if self.shuffle:
            rng.shuffle(paths)
        pending = {name: [] for name in GROUP_ARRAYS}
        pending_count = 0
        for path in paths[worker_id::worker_count]:
            with np.load(path) as data:
                arrays = {name: np.asarray(data[name]) for name in GROUP_ARRAYS}
            count = len(arrays["labels"])
            if count % self.group_size:
                raise ValueError(f"{path} splits a candidate group")
            groups = count // self.group_size
            grouped = {
                name: values.reshape(groups, self.group_size, *values.shape[1:])
                for name, values in arrays.items()
            }
            indices = np.arange(groups)
            if self.quality_keep is not None:
                quality = grouped["quality_codes"][:, 0]
                indices = indices[rng.random(groups) < self.quality_keep[quality]]
            if self.hard_group_ids and self.hard_replay_factor > 1:
                repeats = np.asarray([
                    self.hard_replay_factor
                    if int(grouped["group_ids"][index, 0]) in self.hard_group_ids else 1
                    for index in indices
                ])
                indices = np.repeat(indices, repeats)
            if self.shuffle:
                rng.shuffle(indices)
            if len(indices) == 0:
                continue
            for name, values in grouped.items():
                pending[name].append(values[indices])
            pending_count += len(indices)
            if pending_count < self.batch_groups:
                continue
            combined = {
                name: np.concatenate(chunks, axis=0) for name, chunks in pending.items()
            }
            start = 0
            while pending_count - start >= self.batch_groups:
                end = start + self.batch_groups
                yield {
                    name: torch.from_numpy(np.ascontiguousarray(values[start:end]))
                    for name, values in combined.items()
                }
                start = end
            pending = {
                name: [values[start:]] if start < pending_count else []
                for name, values in combined.items()
            }
            pending_count -= start
        if pending_count:
            combined = {
                name: np.concatenate(chunks, axis=0) for name, chunks in pending.items()
            }
            yield {
                name: torch.from_numpy(np.ascontiguousarray(values))
                for name, values in combined.items()
            }


def augment_feature_groups(features):
    """Apply one rigid XY transform per candidate group directly on the GPU."""
    if features.ndim != 6:
        raise ValueError("Expected grouped features with shape (B,G,C,P,P,P)")
    group_count = features.shape[0]
    rotations = torch.randint(0, 4, (group_count,), device=features.device)
    output = torch.empty_like(features)
    for rotation in range(4):
        mask = rotations == rotation
        if not torch.any(mask):
            continue
        subset = torch.rot90(features[mask], rotation, dims=(3, 4))
        for _ in range(rotation):
            wx, wy = subset[:, :, 2].clone(), subset[:, :, 3].clone()
            gx, gy = subset[:, :, 6].clone(), subset[:, :, 7].clone()
            subset[:, :, 2], subset[:, :, 3] = -wy, wx
            subset[:, :, 6], subset[:, :, 7] = -gy, gx
        output[mask] = subset
    for spatial_dim, wind_channel, goal_channel in ((3, 2, 6), (4, 3, 7)):
        mask = torch.rand(group_count, device=features.device) < 0.5
        if torch.any(mask):
            subset = torch.flip(output[mask], dims=(spatial_dim,))
            subset[:, :, wind_channel].neg_()
            subset[:, :, goal_channel].neg_()
            output[mask] = subset
    return output


def model_outputs(model, features):
    if hasattr(model, "forward_outputs"):
        return model.forward_outputs(features)
    return {"ranking_logit": model(features)}


def listwise_loss(logits, targets, temperature):
    target_distribution = torch.softmax(targets / temperature, dim=1)
    return -(target_distribution * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def ndcg_per_group(scores, relevance):
    order = np.argsort(-scores, axis=1)
    ideal = np.argsort(-relevance, axis=1)
    discounts = 1.0 / np.log2(np.arange(scores.shape[1]) + 2.0)
    gains = np.take_along_axis(relevance, order, axis=1)
    ideal_gains = np.take_along_axis(relevance, ideal, axis=1)
    dcg = (gains * discounts).sum(axis=1)
    idcg = (ideal_gains * discounts).sum(axis=1)
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def calculate_losses(outputs, batch, architecture, args):
    labels = batch["labels"]
    ranking_targets = batch["ranking_targets"]
    logits = outputs.get("score_logit", outputs["ranking_logit"]).squeeze(-1).reshape_as(labels)
    positive_weight = logits.new_tensor(labels.shape[1] - 1.0)
    binary = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
    use_listwise = architecture in ("v5c", "v5d", "v5e")
    listwise = listwise_loss(logits, ranking_targets, args.ranking_temperature) if use_listwise else logits.new_zeros(())
    feasibility = energy = progress = logits.new_zeros(())
    if architecture in ("v5d", "v5e"):
        feasibility_logits = outputs["feasibility_logit"].squeeze(-1).reshape_as(labels)
        feasibility = F.binary_cross_entropy_with_logits(
            feasibility_logits, batch["feasibility_targets"]
        )
        predicted_energy = outputs["energy"].squeeze(-1).reshape_as(labels)
        mask = batch["energy_masks"] > 0.5
        if torch.any(mask):
            energy = F.smooth_l1_loss(predicted_energy[mask], batch["energy_targets"][mask])
        predicted_progress = outputs["progress"].squeeze(-1).reshape_as(labels)
        progress = F.smooth_l1_loss(predicted_progress, batch["progress_targets"])
    total = (
        args.binary_weight * binary + args.listwise_weight * listwise
        + args.feasibility_weight * feasibility + args.energy_weight * energy
        + args.progress_weight * progress
    )
    return total, {
        "binary": binary, "listwise": listwise, "feasibility": feasibility,
        "energy": energy, "progress": progress,
    }, logits


def autocast_context(device, enabled):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def mask_ablation_channels(features, masked_indices):
    """Zero selected inputs after augmentation without mutating shard data."""
    if not masked_indices:
        return features
    features = features.clone()
    features[..., list(masked_indices), :, :, :] = 0.0
    return features


def evaluate(model, loader, device, architecture, args, description):
    model.eval()
    totals = []
    all_scores, all_labels = [], []
    group_scores, group_relevance = [], []
    energy_errors = []
    batches = 0
    with torch.inference_mode():
        for batches, batch in enumerate(tqdm(loader, desc=description, leave=False), 1):
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            batch["features"] = mask_ablation_channels(
                batch["features"], args.masked_channel_indices,
            )
            shape = batch["features"].shape
            flat_features = batch["features"].reshape(-1, *shape[2:])
            if args.channels_last and device.type == "cuda":
                flat_features = flat_features.contiguous(memory_format=torch.channels_last_3d)
            with autocast_context(device, args.amp):
                outputs = model_outputs(model, flat_features)
                total, _parts, logits = calculate_losses(outputs, batch, architecture, args)
            totals.append(float(total.item()))
            scores = torch.sigmoid(logits).cpu().numpy()
            labels = batch["labels"].cpu().numpy()
            all_scores.append(scores.reshape(-1))
            all_labels.append(labels.reshape(-1))
            group_scores.append(scores)
            group_relevance.append(batch["ranking_targets"].cpu().numpy())
            if architecture in ("v5d", "v5e"):
                predicted = outputs["energy"].squeeze(-1).reshape_as(batch["labels"])
                mask = batch["energy_masks"] > 0.5
                energy_errors.extend(torch.abs(
                    predicted[mask] - batch["energy_targets"][mask]
                ).cpu().numpy())
            if args.max_eval_batches and batches >= args.max_eval_batches:
                break
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    roc_auc, pr_auc, accuracy, ece = binary_metrics(labels, scores)
    grouped_scores = np.concatenate(group_scores)
    grouped_relevance = np.concatenate(group_relevance)
    chosen = np.argmax(grouped_scores, axis=1)
    ideal = np.argmax(grouped_relevance, axis=1)
    return {
        "loss": float(np.mean(totals)), "roc_auc": roc_auc, "pr_auc": pr_auc,
        "accuracy": accuracy, "ece": ece, "samples": int(len(scores)),
        "groups": int(len(grouped_scores)), "batches": int(batches),
        "group_top1": float(np.mean(chosen == ideal)),
        "group_ndcg": float(np.mean(ndcg_per_group(grouped_scores, grouped_relevance))),
        "energy_mae": float(np.mean(energy_errors)) if energy_errors else None,
    }


def write_history(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURE_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--batch-groups", type=int, default=192,
        help="Candidate groups per GPU step; 192 means 1536 patches for group size 8.",
    )
    parser.add_argument("--eval-batch-groups", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--quality-ratios", nargs=3, type=float, default=(0.25, 0.30, 0.45))
    parser.add_argument("--binary-weight", type=float, default=1.0)
    parser.add_argument("--listwise-weight", type=float, default=0.5)
    parser.add_argument("--feasibility-weight", type=float, default=0.25)
    parser.add_argument("--energy-weight", type=float, default=0.25)
    parser.add_argument("--progress-weight", type=float, default=0.10)
    parser.add_argument("--ranking-temperature", type=float, default=0.20)
    parser.add_argument("--hard-example-manifest")
    parser.add_argument("--hard-replay-factor", type=int, default=3)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=False,
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--channels-last", action=argparse.BooleanOptionalAction, default=True,
    )
    parser.add_argument(
        "--gpu-augment", action=argparse.BooleanOptionalAction, default=True,
        help="Perform group-consistent rotations/reflections on GPU instead of per-patch Python.",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--top-k-checkpoints", type=int, default=3)
    parser.add_argument(
        "--offline-selection-weights", nargs=3, type=float,
        default=(0.40, 0.30, 0.30), metavar=("PR", "TOP1", "NDCG"),
    )
    parser.add_argument(
        "--skip-test", action="store_true",
        help="Defer test evaluation until online validation has selected a checkpoint.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-wind-channels", action="store_true",
        help="Zero wind_x/y/z and wind-goal-alignment in train/val/test.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    args.masked_channel_indices = tuple(
        CHANNEL_NAMES.index(name) for name in NO_WIND_CHANNELS
    ) if args.no_wind_channels else ()
    if (
        args.batch_groups < 1 or args.eval_batch_groups < 1
        or args.loader_workers < 0 or args.hard_replay_factor < 1
        or args.prefetch_factor < 1 or args.top_k_checkpoints < 1
    ):
        raise ValueError("Batch groups/replay factor must be positive; workers cannot be negative")
    selection_weights = np.asarray(args.offline_selection_weights, dtype=float)
    if np.any(selection_weights < 0) or selection_weights.sum() <= 0:
        raise ValueError("Offline selection weights must be non-negative with a positive sum")
    selection_weights /= selection_weights.sum()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.tf32)
        torch.set_float32_matmul_precision("high" if args.tf32 else "highest")

    root = Path(args.dataset)
    config_path = root / "extract_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("dataset_schema") != "patchcnn3d_grouped_multitask_v1":
        raise ValueError("Trainer requires grouped multitask V1 shards")
    if config.get("feature_version") != FEATURE_VERSION or tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Dataset feature contract does not match the runtime extractor")
    group_size = int(config["group_size"])
    split_paths = {
        split: sorted((root / split).glob("shard-*.npz"))
        for split in ("train", "val", "test")
    }
    if any(not paths for paths in split_paths.values()):
        raise FileNotFoundError("Train, validation, and test shards are required")
    quality_counts = inspect_quality(split_paths["train"], group_size)
    keep = quality_keep_probabilities(quality_counts, args.quality_ratios)

    hard_ids = set()
    hard_manifest_path = Path(args.hard_example_manifest) if args.hard_example_manifest else None
    if args.architecture == "v5e" and hard_manifest_path is None:
        raise ValueError("V5-E requires --hard-example-manifest from its matched V5-D seed")
    if hard_manifest_path:
        manifest = json.loads(hard_manifest_path.read_text(encoding="utf-8"))
        hard_ids = {int(value) for value in manifest["hard_group_ids"]}

    train_set = GroupedShardBatchDataset(
        split_paths["train"], group_size, args.batch_groups, args.seed,
        shuffle=True, quality_keep=keep, hard_group_ids=hard_ids,
        hard_replay_factor=args.hard_replay_factor,
    )
    val_set = GroupedShardBatchDataset(
        split_paths["val"], group_size, args.eval_batch_groups, args.seed,
    )
    test_set = GroupedShardBatchDataset(
        split_paths["test"], group_size, args.eval_batch_groups, args.seed,
    )

    def make_loader(dataset):
        options = {
            "batch_size": None, "num_workers": args.loader_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if args.loader_workers:
            options.update({
                "prefetch_factor": args.prefetch_factor,
                "persistent_workers": bool(args.persistent_workers),
            })
        return DataLoader(dataset, **options)

    train_loader = make_loader(train_set)
    val_loader = make_loader(val_set)
    test_loader = make_loader(test_set)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model = build_patch_cnn_3d(args.architecture, N_CHANNELS, 9).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("--compile requires a PyTorch build with torch.compile")
        model = torch.compile(model)
    checkpoint_model = getattr(model, "_orig_mod", model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)
    except (AttributeError, TypeError):  # pragma: no cover - older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and args.amp)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    last_output = output.with_suffix(".last.pt")
    history_output = output.with_suffix(".history.csv")
    results_output = output.with_suffix(".results.json")
    candidate_dir = output.parent / "candidates"
    candidate_manifest = output.parent / "offline_candidates.json"
    fingerprint = file_fingerprint(config_path, split_paths, (hard_manifest_path,))
    history, start_epoch, stale, best_value, top_candidates = [], 1, 0, -1.0, []
    resume_config = {
        key: getattr(args, key) for key in (
            "architecture", "epochs", "batch_groups", "eval_batch_groups", "lr",
            "weight_decay", "early_stop", "quality_ratios", "binary_weight",
            "listwise_weight", "feasibility_weight", "energy_weight",
            "progress_weight", "ranking_temperature", "hard_replay_factor",
            "seed", "no_augment", "gpu_augment", "amp", "channels_last",
            "top_k_checkpoints", "no_wind_channels",
        )
    }

    if args.resume:
        resume = torch.load(last_output, map_location=device, weights_only=False)
        if resume["dataset_fingerprint"] != fingerprint:
            raise ValueError("Resume checkpoint dataset/hard-mining fingerprint differs")
        if resume.get("resume_config") not in (None, resume_config):
            raise ValueError(
                "Resume checkpoint training configuration differs; use a new output directory"
            )
        checkpoint_model.load_state_dict(resume["state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        if "scaler_state_dict" in resume:
            scaler.load_state_dict(resume["scaler_state_dict"])
        history = list(resume["history"])
        start_epoch = int(resume["epoch"]) + 1
        stale = int(resume["stale"])
        best_value = float(resume["best_value"])
        top_candidates = list(resume.get("top_candidates", ()))

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_set.set_epoch(epoch)
        model.train()
        sums = {name: 0.0 for name in ("total", "binary", "listwise", "feasibility", "energy", "progress")}
        train_batches = 0
        for train_batches, batch in enumerate(tqdm(
            train_loader, desc=f"{args.architecture} seed{args.seed} epoch {epoch}/{args.epochs}", leave=False
        ), 1):
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            if args.gpu_augment and not args.no_augment:
                batch["features"] = augment_feature_groups(batch["features"])
            batch["features"] = mask_ablation_channels(
                batch["features"], args.masked_channel_indices,
            )
            shape = batch["features"].shape
            flat_features = batch["features"].reshape(-1, *shape[2:])
            if args.channels_last and device.type == "cuda":
                flat_features = flat_features.contiguous(memory_format=torch.channels_last_3d)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.amp):
                outputs = model_outputs(model, flat_features)
                loss, parts, _ = calculate_losses(outputs, batch, args.architecture, args)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums["total"] += float(loss.item())
            for name, value in parts.items():
                sums[name] += float(value.item())
            if args.max_train_batches and train_batches >= args.max_train_batches:
                break
        scheduler.step()
        validation = evaluate(
            model, val_loader, device, args.architecture, args,
            f"{args.architecture} seed{args.seed} validation",
        )
        selection_key = "group_top1" if args.architecture in ("v5c", "v5d", "v5e") else "pr_auc"
        current = float(np.dot(selection_weights, np.asarray([
            validation["pr_auc"], validation["group_top1"], validation["group_ndcg"],
        ])))
        epoch_seconds = time.perf_counter() - started
        train_samples = train_batches * args.batch_groups * group_size
        row = {
            "epoch": epoch,
            "train_loss": sums["total"] / max(1, train_batches),
            "train_binary_loss": sums["binary"] / max(1, train_batches),
            "train_listwise_loss": sums["listwise"] / max(1, train_batches),
            "train_feasibility_loss": sums["feasibility"] / max(1, train_batches),
            "train_energy_loss": sums["energy"] / max(1, train_batches),
            "train_progress_loss": sums["progress"] / max(1, train_batches),
            **{f"val_{key}": validation[key] for key in (
                "loss", "pr_auc", "roc_auc", "accuracy", "ece", "group_top1", "group_ndcg", "energy_mae"
            )},
            "val_offline_score": current,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_seconds,
            "train_batches": train_batches,
            "val_batches": validation["batches"],
            "samples_per_second": train_samples / max(epoch_seconds, 1e-9),
            "peak_cuda_memory_gib": (
                torch.cuda.max_memory_allocated(device) / 1024**3
                if device.type == "cuda" else 0.0
            ),
        }
        history.append(row)
        write_history(history_output, history)
        print(
            f"epoch={epoch:03d} loss={row['train_loss']:.4f} "
            f"val_PR={validation['pr_auc']:.4f} top1={validation['group_top1']:.4f} "
            f"NDCG={validation['group_ndcg']:.4f} score={current:.4f} "
            f"speed={row['samples_per_second']:.0f} samples/s "
            f"VRAM={row['peak_cuda_memory_gib']:.2f} GiB"
        )
        checkpoint_payload = {
                "state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in checkpoint_model.state_dict().items()
                },
                "model_config": {
                    "feature_version": FEATURE_VERSION, "channel_names": list(CHANNEL_NAMES),
                    "in_channels": N_CHANNELS, "patch_size": 9,
                    "wind_reference_speed": float(config["wind_reference_speed"]),
                    "architecture": args.architecture,
                    "masked_channels": list(NO_WIND_CHANNELS) if args.no_wind_channels else [],
                    "output_semantics": "candidate_ranking_logit",
                },
                "training_config": vars(args), "dataset_fingerprint": fingerprint,
                "best_epoch": epoch, "selection_metric": "offline_composite",
                "best_selection_value": current, "validation": validation,
                "offline_selection_weights": {
                    "pr_auc": float(selection_weights[0]),
                    "group_top1": float(selection_weights[1]),
                    "group_ndcg": float(selection_weights[2]),
                },
            }
        qualifies = (
            len(top_candidates) < args.top_k_checkpoints
            or current > min(float(item["score"]) for item in top_candidates) + 1e-8
        )
        if qualifies:
            candidate_dir.mkdir(parents=True, exist_ok=True)
            candidate_path = candidate_dir / f"epoch_{epoch:03d}.pt"
            torch.save(checkpoint_payload, candidate_path)
            top_candidates.append({
                "epoch": epoch, "score": current,
                "path": str(candidate_path.resolve()), "validation": validation,
            })
            top_candidates.sort(key=lambda item: (-float(item["score"]), int(item["epoch"])))
            while len(top_candidates) > args.top_k_checkpoints:
                removed = top_candidates.pop()
                removed_path = Path(removed["path"])
                if removed_path.is_file():
                    removed_path.unlink()
            candidate_manifest.write_text(
                json.dumps(top_candidates, indent=2, ensure_ascii=False), encoding="utf-8",
            )
        if current > best_value + 1e-5:
            best_value, stale = current, 0
            torch.save(checkpoint_payload, output)
        else:
            stale += 1
        torch.save({
            "state_dict": checkpoint_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "dataset_fingerprint": fingerprint,
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch, "stale": stale, "best_value": best_value,
            "history": history, "top_candidates": top_candidates,
            "resume_config": resume_config,
        }, last_output)
        if stale >= args.early_stop:
            print(f"early stopping after {stale} stale epochs")
            break

    checkpoint = torch.load(output, map_location=device, weights_only=False)
    checkpoint_model.load_state_dict(checkpoint["state_dict"])
    test = None if args.skip_test else evaluate(
        model, test_loader, device, args.architecture, args, f"{args.architecture} test",
    )
    result = {
        "architecture": args.architecture, "seed": args.seed,
        "model_path": str(output.resolve()), "dataset": str(root.resolve()),
        "dataset_fingerprint": fingerprint, "best_epoch": checkpoint["best_epoch"],
        "selection_metric": checkpoint["selection_metric"],
        "validation": checkpoint["validation"], "test": test,
        "parameter_count": sum(parameter.numel() for parameter in checkpoint_model.parameters()),
        "training_config": vars(args),
        "offline_candidates": top_candidates,
        "performance_options": {
            "batch_groups": args.batch_groups,
            "eval_batch_groups": args.eval_batch_groups,
            "loader_workers": args.loader_workers,
            "prefetch_factor": args.prefetch_factor,
            "persistent_workers": args.persistent_workers,
            "amp": args.amp,
            "tf32": args.tf32,
            "channels_last": args.channels_last,
            "gpu_augment": args.gpu_augment,
        },
        "hard_example_manifest": str(hard_manifest_path.resolve()) if hard_manifest_path else None,
        "hard_group_count": len(hard_ids), "hard_replay_factor": args.hard_replay_factor,
        "debug_limits": {
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
    }
    results_output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {output} and {results_output}")


if __name__ == "__main__":
    main()
