#!/usr/bin/env python3
"""Train the production V7-3 planner-aligned energy ranker."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.energy_candidate_ranker_3d import (  # noqa: E402
    STATE_FEATURE_NAMES, build_energy_candidate_ranker,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    CHANNEL_NAMES, FEATURE_VERSION, NO_WIND_CHANNELS,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


ARCHITECTURES = ("v7_relative",)
VARIANTS = ("full", "neural_only", "no_wind")
NO_WIND_STATE_FEATURES = (
    "parent_g_norm", "edge_energy_norm", "incumbent_energy_norm",
    "rewire_gain_norm",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="v7_relative")
    parser.add_argument(
        "--variant", choices=VARIANTS, default="full",
        help=(
            "full retains V7-3; neural_only removes the explicit physics score; "
            "no_wind masks wind Patch channels and wind-energy-derived state inputs."
        ),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--batch-groups", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ranking-temperature", type=float, default=20.0)
    parser.add_argument(
        "--loss-mode", choices=("v7_composite",), default="v7_composite",
        help="Planner-aligned listwise, pairwise, feasibility and advantage objective.",
    )
    parser.add_argument("--top-k-checkpoints", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    return parser.parse_args()


def shard_batches(dataset, split, batch_groups, rng, shuffle, max_batches=0):
    paths = sorted((dataset / split).glob("shard-*.npz"))
    if shuffle:
        rng.shuffle(paths)
    yielded = 0
    for path in paths:
        with np.load(path) as data:
            arrays = {name: np.asarray(data[name]) for name in (
                "local_features", "global_features", "state_features",
                "q_targets", "feasibility",
            )}
        order = np.arange(len(arrays["q_targets"]))
        if shuffle:
            rng.shuffle(order)
        for start in range(0, len(order), batch_groups):
            selection = order[start:start + batch_groups]
            if len(selection) == 0:
                continue
            yield {name: values[selection] for name, values in arrays.items()}
            yielded += 1
            if max_batches and yielded >= max_batches:
                return


def tensors(batch, device, variant="full"):
    local = batch["local_features"].astype(np.float32)
    global_features = batch["global_features"].astype(np.float32)
    state = batch["state_features"].astype(np.float32)
    if variant == "no_wind":
        local = local.copy()
        global_features = global_features.copy()
        state = state.copy()
        wind_indices = [CHANNEL_NAMES.index(name) for name in NO_WIND_CHANNELS]
        local[:, :, wind_indices] = 0.0
        # Global patches contain the eight spatial channels in their declared
        # order; V7-3 does not consume them, but keep the saved contract clean.
        spatial_names = (
            "traversable", "clearance", "wind_x", "wind_y", "wind_z",
            "wind_goal_alignment", "z_relative", "vertical_clearance",
        )
        global_wind_indices = [spatial_names.index(name) for name in NO_WIND_CHANNELS]
        global_features[:, :, global_wind_indices] = 0.0
        state_indices = [
            STATE_FEATURE_NAMES.index(name) for name in NO_WIND_STATE_FEATURES
        ]
        state[:, :, state_indices] = 0.0
    return {
        "local": torch.from_numpy(local).to(device),
        "global": torch.from_numpy(global_features).to(device),
        "state": torch.from_numpy(state).to(device),
        "q": torch.from_numpy(batch["q_targets"].astype(np.float32)).to(device),
        "feasible": torch.from_numpy(batch["feasibility"].astype(np.bool_)).to(device),
    }


def v7_composite_loss(model, batch, temperature):
    """Planner-aligned objective using only comparisons within each group."""
    outputs = model.group_outputs(batch["local"], batch["state"])
    logits = outputs["score"]
    q = batch["q"]
    feasible = batch["feasible"]
    penalty = q.amax(dim=1, keepdim=True) + 1000.0
    effective_q = torch.where(feasible, q, penalty)
    best = effective_q.amin(dim=1, keepdim=True)
    finite_q = torch.where(feasible, q, q.nanmedian(dim=1, keepdim=True).values)
    q25 = torch.quantile(finite_q, 0.25, dim=1, keepdim=True)
    q75 = torch.quantile(finite_q, 0.75, dim=1, keepdim=True)
    scale = (q75 - q25).clamp_min(1.0)
    regret = (effective_q - best) / scale

    # Listwise target emphasises the best few candidates without depending on
    # the absolute joule scale of a map.
    target = torch.softmax(-regret / max(float(temperature), 1e-6), dim=1)
    listwise = -(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

    # Pairwise supervision is weighted by the actual robust regret gap.
    score_diff = logits[:, :, None] - logits[:, None, :]
    regret_diff = regret[:, :, None] - regret[:, None, :]
    desired = -torch.sign(regret_diff)
    pair_mask = (regret_diff.abs() > 1e-5)
    pair_weight = regret_diff.abs().clamp(max=4.0)
    pairwise_terms = F.softplus(-desired * score_diff) * pair_weight
    pairwise = pairwise_terms[pair_mask].mean() if pair_mask.any() else logits.sum() * 0.0

    feasibility_logits = outputs["feasibility_logits"]
    feasibility_target = feasible.float()
    bce = F.binary_cross_entropy_with_logits(
        feasibility_logits, feasibility_target, reduction="none",
    )
    probability = torch.sigmoid(feasibility_logits)
    focal_weight = torch.where(feasible, 1.0 - probability, probability).pow(2.0)
    feasibility_loss = (focal_weight * bce).mean()

    advantage_target = -regret.clamp(max=4.0)
    advantage_loss = F.smooth_l1_loss(outputs["advantage"], advantage_target)
    confidence_target = torch.exp(
        -(outputs["advantage"].detach() - advantage_target).abs()
    )
    confidence_loss = F.mse_loss(outputs["confidence"], confidence_target)
    total = (
        listwise + 0.30 * pairwise + 0.20 * feasibility_loss
        + 0.20 * advantage_loss + 0.05 * confidence_loss
    )
    return total, logits, {
        "listwise": listwise, "pairwise": pairwise,
        "feasibility": feasibility_loss, "advantage": advantage_loss,
        "confidence": confidence_loss,
    }


def loss_and_logits(model, batch, args):
    return v7_composite_loss(model, batch, args.ranking_temperature)[:2]


def evaluate(model, dataset, split, args, device):
    model.eval()
    losses, regrets, correct, groups = [], [], 0, 0
    rng = random.Random(args.seed)
    with torch.inference_mode():
        for raw in shard_batches(dataset, split, args.batch_groups, rng, False, args.max_batches):
            batch = tensors(raw, device, args.variant)
            loss, logits = loss_and_logits(model, batch, args)
            predicted = logits.argmax(dim=1)
            ideal = batch["q"].argmin(dim=1)
            chosen_q = batch["q"].gather(1, predicted[:, None]).squeeze(1)
            ideal_q = batch["q"].gather(1, ideal[:, None]).squeeze(1)
            count = len(predicted)
            losses.append(float(loss) * count)
            regrets.append(float((chosen_q - ideal_q).sum()))
            correct += int((predicted == ideal).sum())
            groups += count
    return {
        "loss": sum(losses) / max(1, groups),
        "mean_regret_j": sum(regrets) / max(1, groups),
        "top1": correct / max(1, groups), "groups": groups,
    }


def checkpoint_payload(model, args, epoch, metrics):
    score_mode = "neural_only" if args.variant == "neural_only" else "full"
    masked_channels = NO_WIND_CHANNELS if args.variant == "no_wind" else ()
    masked_state = NO_WIND_STATE_FEATURES if args.variant == "no_wind" else ()
    return {
        "state_dict": model.state_dict(),
        "model_config": {
            "model_family": "energy_candidate_ranker3d",
            "architecture": args.architecture,
            "score_mode": score_mode,
            "ablation_variant": args.variant,
            "feature_version": FEATURE_VERSION,
            "channel_names": list(CHANNEL_NAMES),
            "in_channels": len(CHANNEL_NAMES), "patch_size": 9,
            "wind_reference_speed": 15.0,
            "use_state": True, "use_global": False,
            "use_physics_score": score_mode == "full",
            "use_physics_residual": score_mode == "full", "use_set_attention": False,
            "groupwise": True, "cheap_state": True,
            "use_relative_state": True, "dual_phase": False,
            "confidence_gate": False,
            "state_features": 12, "global_patch_size": 9, "global_stride": 4,
            "masked_channels": list(masked_channels),
            "masked_state_features": list(masked_state),
            "output_semantics": "higher_is_lower_online_energy_Q",
        },
        "training": vars(args), "epoch": epoch, "validation": metrics,
    }


def main():
    args = parse_args()
    if min(args.epochs, args.early_stop, args.batch_groups, args.top_k_checkpoints) < 1:
        raise ValueError("Epoch, patience, batch, and checkpoint counts must be positive")
    dataset = Path(args.dataset).resolve()
    output = Path(args.output).resolve()
    config = json.loads((dataset / "extract_config.json").read_text(encoding="utf-8"))
    if config.get("dataset_schema") not in (
        "online_energy_candidate_groups_v1", "online_energy_candidate_groups_v2",
        "online_energy_candidate_groups_v3",
    ):
        raise ValueError("Trainer requires an online energy candidate-group dataset")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    score_mode = "neural_only" if args.variant == "neural_only" else "full"
    model = build_energy_candidate_ranker(
        args.architecture, score_mode=score_mode
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate_dir = output.parent / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    last_path = output.with_suffix(".last.pt")
    start_epoch, stale, history, top = 1, 0, [], []
    if args.resume and last_path.is_file():
        resume = torch.load(last_path, map_location=device, weights_only=False)
        if resume.get("model_config", {}).get("ablation_variant", "full") != args.variant:
            raise ValueError("Resume checkpoint ablation variant does not match --variant")
        model.load_state_dict(resume["state_dict"])
        optimizer.load_state_dict(resume["optimizer"])
        start_epoch = int(resume["epoch"]) + 1
        stale, history, top = int(resume["stale"]), resume["history"], resume["top"]
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch)
        running, seen = 0.0, 0
        batches = shard_batches(dataset, "train", args.batch_groups, rng, True, args.max_batches)
        for raw in tqdm(batches, desc=f"{args.architecture} epoch {epoch}/{args.epochs}", dynamic_ncols=True):
            batch = tensors(raw, device, args.variant)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                loss, logits = loss_and_logits(model, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            seen += 1
        validation = evaluate(model, dataset, "val", args, device)
        record = {"epoch": epoch, "train_loss": running / max(1, seen), **validation}
        history.append(record)
        print(
            f"epoch={epoch:03d} train={record['train_loss']:.4f} "
            f"val_regret={validation['mean_regret_j']:.3f}J top1={validation['top1']:.4f}"
        )
        payload = checkpoint_payload(model, args, epoch, validation)
        score = float(validation["mean_regret_j"])
        candidate_path = candidate_dir / f"epoch_{epoch:03d}.pt"
        if len(top) < args.top_k_checkpoints or score < max(item["score"] for item in top):
            torch.save(payload, candidate_path)
            top.append({"epoch": epoch, "score": score, "path": str(candidate_path.resolve()), "validation": validation})
            top.sort(key=lambda item: (item["score"], -item["validation"]["top1"]))
            while len(top) > args.top_k_checkpoints:
                removed = top.pop()
                Path(removed["path"]).unlink(missing_ok=True)
            stale = 0
        else:
            stale += 1
        torch.save({
            **payload, "optimizer": optimizer.state_dict(), "stale": stale,
            "history": history, "top": top,
        }, last_path)
        if stale >= args.early_stop:
            print(f"Early stopping after {epoch} epochs")
            break
    if not top:
        raise RuntimeError("Training produced no checkpoint")
    shutil.copy2(top[0]["path"], output)
    test = evaluate(model=load_model(output, device), dataset=dataset, split="test", args=args, device=device)
    result = {
        "architecture": args.architecture, "variant": args.variant,
        "loss_mode": args.loss_mode,
        "history": history, "top_candidates": top, "test": test,
    }
    output.with_suffix(".results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output.parent / "offline_candidates.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    print(f"Saved {args.architecture} to {output}; test regret={test['mean_regret_j']:.3f} J")


def load_model(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    config = payload["model_config"]
    model = build_energy_candidate_ranker(
        config["architecture"], score_mode=config.get("score_mode", "full")
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    return model


if __name__ == "__main__":
    main()
