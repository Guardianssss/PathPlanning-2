#!/usr/bin/env python3
"""Train the center-aware 12-channel PatchCNN3D."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (
    CHANNEL_NAMES, FEATURE_VERSION, N_CHANNELS, PatchCNN3D,
)


def augment_patch(patch):
    """Rotate/reflect geometry and transform vector-valued channels consistently."""
    patch = patch.copy()
    k = np.random.randint(4)
    if k:
        patch = np.rot90(patch, k=k, axes=(1, 2)).copy()
        for _ in range(k):
            wx, wy = patch[2].copy(), patch[3].copy()
            gx, gy = patch[6].copy(), patch[7].copy()
            patch[2], patch[3] = -wy, wx
            patch[6], patch[7] = -gy, gx
    if np.random.random() < 0.5:
        patch = patch[:, ::-1, :, :].copy()
        patch[2] *= -1; patch[6] *= -1
    if np.random.random() < 0.5:
        patch = patch[:, :, ::-1, :].copy()
        patch[3] *= -1; patch[7] *= -1
    return patch


class PatchShardDataset(Dataset):
    def __init__(self, path, augment=False):
        data = np.load(path)
        self.features = data["features"].astype(np.float32)
        self.labels = data["labels"].astype(np.float32)
        self.augment = augment
        if self.features.shape[1] != N_CHANNELS:
            raise ValueError(f"{path} has {self.features.shape[1]} channels; expected {N_CHANNELS}.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        patch = self.features[index]
        if self.augment:
            patch = augment_patch(patch)
        return torch.from_numpy(patch), torch.tensor(self.labels[index])


def load_split(root, split, augment):
    datasets = [PatchShardDataset(path, augment) for path in sorted((root / split).glob("shard-*.npz"))]
    if not datasets:
        raise FileNotFoundError(f"No shards found in {root / split}")
    return ConcatDataset(datasets), datasets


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
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    root = Path(args.dataset)
    feature_config = json.loads((root / "extract_config.json").read_text(encoding="utf-8"))
    if feature_config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Dataset feature version is incompatible with this trainer.")
    if tuple(feature_config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Dataset channel order is incompatible with this trainer.")
    patch_size = int(feature_config["patch_size"])
    train_set, train_parts = load_split(root, "train", not args.no_augment)
    val_set, val_parts = load_split(root, "val", False)
    n_pos = sum(int(part.labels.sum()) for part in train_parts)
    n_neg = sum(len(part) for part in train_parts) - n_pos
    pos_weight = torch.tensor(n_neg / max(1, n_pos), dtype=torch.float32)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PatchCNN3D(N_CHANNELS, patch_size).to(device)
    pos_weight = pos_weight.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best = None; best_pr_auc = -1.0; stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train(); train_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features).squeeze(1)
            bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            loss = bce + args.ranking_weight * ranking_loss(logits, labels)
            loss.backward(); optimizer.step(); train_loss += float(loss.item())
        scheduler.step()

        model.eval(); val_loss = 0.0; scores = []; labels_all = []
        with torch.inference_mode():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                logits = model(features).squeeze(1)
                val_loss += float(F.binary_cross_entropy_with_logits(logits, labels).item())
                scores.extend(torch.sigmoid(logits).cpu().numpy())
                labels_all.extend(labels.cpu().numpy())
        scores = np.asarray(scores); labels_array = np.asarray(labels_all)
        roc_auc, pr_auc, accuracy, ece = binary_metrics(labels_array, scores)
        print(
            f"epoch={epoch:03d} train_loss={train_loss/max(1,len(train_loader)):.4f} "
            f"val_loss={val_loss/max(1,len(val_loader)):.4f} ROC-AUC={roc_auc:.4f} "
            f"PR-AUC={pr_auc:.4f} accuracy={accuracy:.4f} ECE={ece:.4f}"
        )
        if pr_auc > best_pr_auc + 1e-5:
            best_pr_auc = pr_auc; stale = 0
            best = {
                "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "model_config": {
                    "feature_version": FEATURE_VERSION,
                    "channel_names": list(CHANNEL_NAMES), "in_channels": N_CHANNELS,
                    "patch_size": patch_size,
                    "wind_reference_speed": float(feature_config["wind_reference_speed"]),
                    "architecture": "center_context_patchcnn3d_v1",
                },
                "training_config": vars(args), "best_epoch": epoch,
                "best_val_pr_auc": pr_auc, "best_val_roc_auc": roc_auc,
                "best_val_ece": ece,
            }
        else:
            stale += 1
            if stale >= args.early_stop:
                break
    if best is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best, output)
    print(f"Saved {output}; best validation PR-AUC={best_pr_auc:.4f}")


if __name__ == "__main__":
    main()
