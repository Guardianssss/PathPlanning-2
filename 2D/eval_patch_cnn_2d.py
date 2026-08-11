"""Evaluate a strict 2D PatchCNN checkpoint on a shard split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from planning_common_2d import save_json
from train_patch_cnn_2d import StreamingShardDataset, evaluate_model, scan_shards

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_2d import (
    load_patch_cnn_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    model, _, model_config = load_patch_cnn_checkpoint(args.checkpoint, args.device)
    dataset_config = json.loads((Path(args.dataset) / "feature_config.json").read_text(encoding="utf-8"))
    for key in ("feature_version", "channel_names", "patch_size", "wind_reference_speed"):
        if model_config.get(key) != dataset_config.get(key):
            raise ValueError(f"Checkpoint/dataset mismatch for {key}.")
    paths = sorted((Path(args.dataset) / args.split).glob("shard-*.npz"))
    stats = scan_shards(paths, args.split)
    dataset = StreamingShardDataset(
        paths, shuffle=False, seed=0, stats=stats
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.loader_workers
    )
    loss, metrics = evaluate_model(model, loader, args.device, prefix=args.split)
    payload = {"split": args.split, "sample_count": len(dataset), "loss": loss, **metrics}
    print(json.dumps(payload, indent=2))
    if args.output:
        save_json(args.output, payload)


if __name__ == "__main__":
    main()
