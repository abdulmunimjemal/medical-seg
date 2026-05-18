"""Bin per-sample metrics by lesion size + contrast, plot histograms, save worst cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


SIZE_BINS = [(0.0, 0.05, "small"), (0.05, 0.15, "medium"), (0.15, 1.0, "large")]


def size_bin_for(area_fraction: float) -> str:
    for lo, hi, name in SIZE_BINS:
        if lo <= area_fraction < hi:
            return name
    return SIZE_BINS[-1][2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True,
                   help="JSON output from src.eval.metrics")
    p.add_argument("--data-root", type=Path, required=True,
                   help="root with image+mask folders (e.g., data/isic)")
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/failure_analysis"))
    p.add_argument("--top-k", type=int, default=10)
    args = p.parse_args()

    with open(args.results) as f:
        data = json.load(f)
    per = data["_per_sample"]
    names = per["names"]
    dice = np.array(per["dice"])

    # compute lesion-area fraction per sample from mask
    bins = []
    mask_dir = args.data_root / f"{args.split}_masks"
    for n in names:
        mp = next(mask_dir.rglob(f"{n}_segmentation.png"), None) or next(mask_dir.rglob(f"{n}.png"), None)
        if mp is None:
            bins.append("unknown")
            continue
        m = np.array(Image.open(mp).convert("L")) > 127
        bins.append(size_bin_for(m.mean()))
    bins = np.array(bins)

    # histogram of dice per size bin
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in ["small", "medium", "large"]:
        vals = dice[bins == label]
        if len(vals):
            ax.hist(vals, bins=20, alpha=0.5, label=f"{label} (n={len(vals)}, μ={vals.mean():.3f})")
    ax.set_xlabel("Dice")
    ax.set_ylabel("count")
    ax.set_title("Dice distribution by lesion size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "dice_by_size.png", dpi=150)
    plt.close(fig)

    # worst k cases
    order = np.argsort(dice)
    worst = [(names[i], float(dice[i]), bins[i]) for i in order[: args.top_k]]
    best  = [(names[i], float(dice[i]), bins[i]) for i in order[-args.top_k:][::-1]]
    with open(args.out_dir / "worst_best.json", "w") as f:
        json.dump({"worst": worst, "best": best, "by_size": {
            label: float(np.mean(dice[bins == label])) if (bins == label).any() else float("nan")
            for label in ["small", "medium", "large"]
        }}, f, indent=2)
    print(f"[saved] {args.out_dir}/dice_by_size.png + worst_best.json")
    print(f"        worst 3: {worst[:3]}")
    print(f"        best 3:  {best[:3]}")


if __name__ == "__main__":
    main()
