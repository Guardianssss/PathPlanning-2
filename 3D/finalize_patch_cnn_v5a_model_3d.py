#!/usr/bin/env python3
"""Calibrate V5-A4 into V5-A5 or evaluate a selected checkpoint once."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "3D"))

from train_patch_cnn_multitask_3d import (  # noqa: E402
    GroupedShardBatchDataset, autocast_context, evaluate,
)
from python_motion_planning.path_planner.sample_search.nn_sampling_patch_3d import (  # noqa: E402
    CHANNEL_NAMES, FEATURE_VERSION, N_CHANNELS, build_patch_cnn_3d,
    load_patch_cnn_checkpoint,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "evaluate"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-batch-groups", type=int, default=128)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    return parser.parse_args()


def resolve_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(
        "cuda" if requested == "auto" and torch.cuda.is_available()
        else "cpu" if requested == "auto" else requested
    )


def dataset_loader(root, split, config, args):
    paths = sorted((root / split).glob("shard-*.npz"))
    if not paths:
        raise FileNotFoundError(root / split)
    dataset = GroupedShardBatchDataset(
        paths, int(config["group_size"]), args.eval_batch_groups, seed=42,
    )
    options = {
        "batch_size": None,
        "num_workers": args.loader_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.loader_workers:
        options.update({
            "prefetch_factor": args.prefetch_factor,
            "persistent_workers": False,
        })
    return DataLoader(dataset, **options)


def collect_logits(model, loader, device, args):
    model.eval()
    logits, labels = [], []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, 1):
            features = batch["features"].to(device, non_blocking=True)
            shape = features.shape
            features = features.reshape(-1, *shape[2:])
            if args.channels_last and device.type == "cuda":
                features = features.contiguous(memory_format=torch.channels_last_3d)
            with autocast_context(device, args.amp):
                current = model(features).squeeze(-1)
            logits.append(current.float().cpu())
            labels.append(batch["labels"].reshape(-1).float().cpu())
            if args.max_eval_batches and batch_index >= args.max_eval_batches:
                break
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits, labels):
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.25, max_iter=80, line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(logits / temperature, labels)
        loss.backward()
        return loss

    before = float(F.binary_cross_entropy_with_logits(logits, labels))
    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    after = float(F.binary_cross_entropy_with_logits(logits / temperature, labels))
    return temperature, before, after


def calibrate(root, config, model_path, output, device, args):
    source = torch.load(model_path, map_location="cpu", weights_only=False)
    if source["model_config"].get("architecture") != "v5a4":
        raise ValueError("Calibration source must be a selected V5-A4 checkpoint")
    model = build_patch_cnn_3d("v5a4", N_CHANNELS, 9).to(device)
    model.load_state_dict(source["state_dict"])
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    logits, labels = collect_logits(
        model, dataset_loader(root, "val", config, args), device, args,
    )
    temperature, nll_before, nll_after = fit_temperature(logits, labels)

    calibrated_model = build_patch_cnn_3d("v5a5", N_CHANNELS, 9)
    incompatible = calibrated_model.load_state_dict(source["state_dict"], strict=False)
    if set(incompatible.missing_keys) != {"score_temperature"} or incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected A4-to-A5 state mismatch: {incompatible}")
    calibrated_model.score_temperature.fill_(temperature)
    payload = dict(source)
    payload["state_dict"] = calibrated_model.state_dict()
    payload["model_config"] = dict(source["model_config"])
    payload["model_config"].update({
        "architecture": "v5a5",
        "score_temperature": temperature,
        "ranking_mode": "calibrated_gumbel_top_k",
    })
    payload["calibration"] = {
        "split": "validation",
        "method": "single-temperature scaling",
        "temperature": temperature,
        "binary_nll_before": nll_before,
        "binary_nll_after": nll_after,
        "sample_n": int(len(labels)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(
        f"Saved calibrated V5-A5: {output}\n"
        f"temperature={temperature:.6f}, validation NLL {nll_before:.6f} -> {nll_after:.6f}"
    )


def evaluate_selected(root, config, model_path, device, args):
    model, _extractor, model_config = load_patch_cnn_checkpoint(model_path, device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    architecture = model_config["architecture"]
    eval_args = SimpleNamespace(
        binary_weight=1.0, listwise_weight=0.0,
        feasibility_weight=0.0, energy_weight=0.0, progress_weight=0.0,
        ranking_temperature=0.20, max_eval_batches=args.max_eval_batches,
        amp=args.amp, channels_last=args.channels_last,
    )
    metrics = evaluate(
        model, dataset_loader(root, "test", config, args), device,
        architecture, eval_args, f"{architecture} final test",
    )
    result_path = model_path.with_suffix(".results.json")
    result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.is_file() else {}
    )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    result.update({
        "architecture": architecture,
        "model_path": str(model_path.resolve()),
        "dataset": str(root.resolve()),
        "best_epoch": checkpoint.get("best_epoch"),
        "selection_metric": checkpoint.get("selection_metric", "online_validation"),
        "validation": checkpoint.get("validation"),
        "test": metrics,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "calibration": checkpoint.get("calibration"),
        "test_evaluated_after_model_selection": True,
    })
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved final test metrics: {result_path}")


def main():
    args = parse_args()
    root = Path(args.dataset).resolve()
    config = json.loads((root / "extract_config.json").read_text(encoding="utf-8"))
    if config.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Dataset feature version does not match the model runtime")
    if tuple(config.get("channel_names", ())) != CHANNEL_NAMES:
        raise ValueError("Dataset channel contract does not match the model runtime")
    model_path = Path(args.model).resolve()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if args.mode == "calibrate":
        if not args.output:
            raise ValueError("--output is required in calibrate mode")
        calibrate(root, config, model_path, Path(args.output).resolve(), device, args)
    else:
        evaluate_selected(root, config, model_path, device, args)


if __name__ == "__main__":
    main()
