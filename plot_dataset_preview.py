"""
@file: plot_dataset_preview.py
@brief: Visualize PatchCNN training dataset — channel patches + label distribution.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PACKAGE_SRC = PROJECT_ROOT / "python_motion_planning-2.0" / "src"
if str(LOCAL_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_PACKAGE_SRC))

CHANNEL_NAMES = [
    "Ch0: traversable",
    "Ch1: wind_alignment",
    "Ch2: clearance",
    "Ch3: corridor_progress",
    "Ch4: goal_proximity",
    "Ch5: wind_gradient",
]

CHANNEL_CMAP = [
    "Greys_r",   # traversable
    "RdBu_r",    # wind_alignment
    "viridis",   # clearance
    "magma",     # corridor_progress
    "plasma",    # goal_proximity
    "inferno",   # wind_gradient
]


def main():
    dataset_dir = Path("datasets/sampling_patch_v7")
    train_dir = dataset_dir / "train"
    shards = sorted(train_dir.glob("shard-*.npz"))
    if not shards:
        print(f"No shards found in {train_dir}")
        return

    feats_list, labs_list = [], []
    for s in shards:
        d = np.load(s)
        feats_list.append(d["features"])
        labs_list.append(d["labels"])
    feats = np.concatenate(feats_list)
    labs = np.concatenate(labs_list)
    N, C, H, W = feats.shape
    print(f"Loaded: N={N}, C={C}, H={H}, W={W}")

    rng = np.random.RandomState(42)
    pos_idx = np.where(labs > 0.7)[0]
    neg_idx = np.where(labs < 0.1)[0]
    pos_pick = rng.choice(pos_idx, size=min(2, len(pos_idx)), replace=False)
    neg_pick = rng.choice(neg_idx, size=min(2, len(neg_idx)), replace=False)

    # ---- Channel preview: 4 rows x 6 cols ----
    # Row 0: header (channel names)
    # Row 1: high-quality sample 1
    # Row 2: high-quality sample 2
    # Row 3: low-quality sample
    fig, axes = plt.subplots(4, 6, figsize=(18, 12), constrained_layout=True)

    for ch in range(6):
        axes[0, ch].text(0.5, 0.5, CHANNEL_NAMES[ch], ha="center", va="center",
                        fontsize=10, fontweight="bold", transform=axes[0, ch].transAxes)
        axes[0, ch].axis("off")

    samples = [int(pos_pick[0]), int(pos_pick[1]), int(neg_pick[0])]
    row_labels = [f"High quality (label={labs[samples[0]]:.2f})",
                  f"High quality (label={labs[samples[1]]:.2f})",
                  f"Low quality  (label={labs[samples[2]]:.2f})"]

    for row_i, idx in enumerate(samples):
        for ch in range(6):
            ax = axes[row_i + 1, ch]
            ax.imshow(feats[idx, ch], cmap=CHANNEL_CMAP[ch], origin="lower",
                     interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if ch == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=8, fontweight="bold")

    fig.suptitle(f"PatchCNN Dataset  —  {N} samples, {C} channels, {H}×{W} patch",
                fontsize=13, fontweight="bold")
    fig.savefig("dataset_preview.png", dpi=200, bbox_inches="tight")
    print("Saved: dataset_preview.png")
    plt.close(fig)

    # ---- Label distribution ----
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(labs, bins=50, color="#4a90d9", edgecolor="white", linewidth=0.5, alpha=0.85)
    ax2.axvline(0.5, color="#d62728", linestyle="--", linewidth=1, alpha=0.7,
               label="pos/neg boundary")
    n_pos = int((labs > 0.5).sum())
    n_neg = int((labs <= 0.5).sum())
    ax2.set_xlabel("Label value", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title(f"Label Distribution  (N={N}, positive={n_pos}, negative={n_neg})",
                 fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    fig2.savefig("dataset_label_dist.png", dpi=200, bbox_inches="tight")
    print("Saved: dataset_label_dist.png")
    plt.close(fig2)


if __name__ == "__main__":
    main()
