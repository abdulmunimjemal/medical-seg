"""Pick N test images and save side-by-side qualitative figures: input | U-Net | SAM 2 | GT."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data.transforms import build_eval_transform
from src.demo.app import Demo, contour_overlay, overlay
from src.eval.metrics import dice as dice_metric
from src.eval.metrics import iou as iou_metric


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-easy", type=int, default=3, help="Top-Dice (easy) samples to show")
    p.add_argument("--n-hard", type=int, default=3, help="Bottom-Dice (hard) samples to show")
    p.add_argument("--unet", type=Path, default=Path("checkpoints/unet_kvasir_best.pt"))
    p.add_argument("--sam2", type=Path, default=Path("checkpoints/sam2_kvasir_best.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/qualitative"))
    p.add_argument("--unet-results", type=Path, default=Path("outputs/unet_kvasir_best_kvasir_test.json"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    demo = Demo(args.unet, args.sam2, image_size=256)

    # Load per-sample U-Net dice scores to choose easy/hard cases
    with open(args.unet_results) as f:
        per = json.load(f)["_per_sample"]
    names = per["names"]
    dice_arr = np.array(per["dice"])
    order = np.argsort(dice_arr)
    hard_idx = order[: args.n_hard]
    easy_idx = order[-args.n_easy:][::-1]
    picks = [(names[i], "hard", float(dice_arr[i])) for i in hard_idx] + \
            [(names[i], "easy", float(dice_arr[i])) for i in easy_idx]

    img_dir = Path("data/kvasir/Kvasir-SEG/images")
    mask_dir = Path("data/kvasir/Kvasir-SEG/masks")

    summary_rows = []
    for name, tier, unet_dice in picks:
        img_path = img_dir / f"{name}.jpg"
        mask_path = mask_dir / f"{name}.jpg"
        if not img_path.exists() or not mask_path.exists():
            print(f"[skip] {name} (missing file)")
            continue
        pil_img = Image.open(img_path).convert("RGB")
        pil_mask = Image.open(mask_path).convert("L")
        gallery, status = demo.predict(pil_img, pil_mask, sam_prompt_pad=10)

        # gallery layout: [input, U-Net, SAM, GT]
        items = [(im, cap) for im, cap in gallery]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
        for ax, (img, cap) in zip(axes, items):
            ax.imshow(img)
            ax.set_title(cap, fontsize=10)
            ax.axis("off")
        fig.suptitle(f"{name}  ({tier}, U-Net Dice {unet_dice:.3f})", fontsize=12)
        fig.tight_layout()
        out_path = args.out_dir / f"{tier}_{name}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {out_path}  ({status})")
        summary_rows.append({"name": name, "tier": tier, "unet_dice": unet_dice})

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2))
    print(f"[summary] {summary_path}")


if __name__ == "__main__":
    main()
