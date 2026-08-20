#!/usr/bin/env python3
"""Mine high-loss training candidate groups for V5-E replay."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    load_patch_cnn_checkpoint,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fraction", type=float, default=0.20)
    parser.add_argument("--max-groups-per-scenario", type=int, default=16)
    parser.add_argument("--batch-groups", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.fraction < 1:
        raise ValueError("--fraction must lie strictly between zero and one")
    if args.max_groups_per_scenario < 1 or args.batch_groups < 1:
        raise ValueError("Group limits must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model, _extractor, config = load_patch_cnn_checkpoint(args.model, device)
    if config.get("architecture") != "v5d":
        raise ValueError("Hard-example mining requires the matched V5-D checkpoint")
    dataset = Path(args.dataset)
    dataset_config = json.loads((dataset / "extract_config.json").read_text(encoding="utf-8"))
    group_size = int(dataset_config["group_size"])
    records = []
    paths = sorted((dataset / "train").glob("shard-*.npz"))
    model.eval()
    with torch.inference_mode():
        for path in tqdm(paths, desc="hard-example mining"):
            with np.load(path) as data:
                features = np.asarray(data["features"], dtype=np.float32)
                labels = np.asarray(data["labels"], dtype=np.float32).reshape(-1, group_size)
                group_ids = np.asarray(data["group_ids"], dtype=np.int64).reshape(-1, group_size)[:, 0]
                scenario_ids = np.asarray(data["scenario_ids"], dtype=np.int64).reshape(-1, group_size)[:, 0]
                energy_targets = np.asarray(data["energy_targets"], dtype=np.float32).reshape(-1, group_size)
            group_count = len(group_ids)
            for start in range(0, group_count, args.batch_groups):
                end = min(group_count, start + args.batch_groups)
                tensor = torch.from_numpy(
                    features[start * group_size:end * group_size]
                ).to(device)
                outputs = model.forward_outputs(tensor)
                logits = outputs["score_logit"].squeeze(-1).reshape(end - start, group_size)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()
                predicted_energy = outputs["energy"].squeeze(-1).reshape(end - start, group_size).cpu().numpy()
                for local in range(end - start):
                    index = start + local
                    teacher = int(np.argmax(labels[index]))
                    selected = int(np.argmax(probabilities[local]))
                    teacher_probability = max(float(probabilities[local, teacher]), 1e-12)
                    list_loss = -np.log(teacher_probability)
                    energy_error = abs(float(predicted_energy[local, teacher] - energy_targets[index, teacher]))
                    records.append({
                        "group_id": int(group_ids[index]),
                        "scenario_id": int(scenario_ids[index]),
                        "teacher_probability": teacher_probability,
                        "selected_index": selected,
                        "teacher_index": teacher,
                        "top1_correct": int(selected == teacher),
                        "list_loss": float(list_loss),
                        "energy_error": energy_error,
                        "difficulty": float(list_loss + 0.25 * energy_error),
                    })

    records.sort(key=lambda row: row["difficulty"], reverse=True)
    target_count = max(1, int(round(len(records) * args.fraction)))
    per_scenario = defaultdict(int)
    selected = []
    for row in records:
        scenario = row["scenario_id"]
        if per_scenario[scenario] >= args.max_groups_per_scenario:
            continue
        selected.append(row)
        per_scenario[scenario] += 1
        if len(selected) >= target_count:
            break
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "patchcnn3d_hard_groups_v1",
        "source_model": str(Path(args.model).resolve()),
        "dataset": str(dataset.resolve()),
        "fraction_requested": args.fraction,
        "candidate_group_count": len(records),
        "hard_group_count": len(selected),
        "max_groups_per_scenario": args.max_groups_per_scenario,
        "hard_group_ids": [row["group_id"] for row in selected],
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(f"Saved {len(selected)}/{len(records)} hard groups to {output}")


if __name__ == "__main__":
    main()
