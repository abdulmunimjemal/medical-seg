"""Segmentation metrics + evaluation harness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from medpy.metric.binary import hd95
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import DRIVEDataset, ISICDataset, KvasirDataset
from src.models.sam2_adapter import SAM2Adapter, SAM2Config
from src.models.unet import UNet
from src.train.common import load_config, pick_device


# ---------- core metrics ----------

def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    inter = (pred * gt).sum()
    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps))


def iou(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    return float((inter + eps) / (union + eps))


def sensitivity(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    tp = (pred * gt).sum()
    fn = ((1 - pred) * gt).sum()
    return float((tp + eps) / (tp + fn + eps))


def specificity(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    tn = ((1 - pred) * (1 - gt)).sum()
    fp = (pred * (1 - gt)).sum()
    return float((tn + eps) / (tn + fp + eps))


def hausdorff95(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    return float(hd95(pred.astype(bool), gt.astype(bool)))


METRIC_FNS = {
    "dice": dice,
    "iou": iou,
    "sensitivity": sensitivity,
    "specificity": specificity,
    "hausdorff95": hausdorff95,
}


# ---------- model loading ----------

def load_model(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload["state_dict"]
    name = checkpoint.stem
    if name.startswith("unet_"):
        model = UNet(in_ch=3, n_classes=1)
        model.load_state_dict(state)
        kind = "unet"
    elif name.startswith("sam2_"):
        cfg = payload.get("config", {}).get("train", {}).get("sam2", {})
        sam_cfg = SAM2Config(
            pretrained=payload.get("pretrained", "models/sam-vit-base"),
            lora_rank=cfg.get("lora_rank", 8),
            lora_alpha=cfg.get("lora_alpha", 16),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            freeze_image_encoder=cfg.get("freeze_image_encoder", False),
            prompt=cfg.get("prompt", "bbox"),
            encoder_input_size=payload.get("encoder_input_size", 1024),
        )
        model = SAM2Adapter(sam_cfg)
        model.load_state_dict(state, strict=False)
        kind = "sam2"
    else:
        raise ValueError(f"can't infer model type from {checkpoint.name}")
    model.to(device).eval()
    return model, kind


def build_dataset(name: str, cfg: dict, split: str):
    if name == "isic":
        d = cfg["data"]["isic"]
        return ISICDataset(d["root"], split=split, image_size=d["image_size"])
    if name == "drive":
        d = cfg["data"]["drive"]
        return DRIVEDataset(d["root"], split=split, image_size=d["image_size"])
    if name == "kvasir":
        d = cfg["data"]["kvasir"]
        return KvasirDataset(d["root"], split=split, image_size=d["image_size"])
    raise ValueError(name)


def evaluate(model, kind: str, loader, device, metrics: list[str]) -> dict:
    """Returns dict: {metric_name: {"mean": float, "std": float, "per_sample": [..]}}."""
    per_sample: dict[str, list[float]] = {m: [] for m in metrics}
    names: list[str] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval"):
            img = batch["image"].to(device)
            gt  = batch["mask"].to(device)
            names.extend(batch["name"])

            if kind == "unet":
                logits = model(img)
            else:
                logits = model(pixel_values=img, gt_mask=gt)

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).cpu().numpy().astype(np.uint8)
            gts   = gt.cpu().numpy().astype(np.uint8)

            for i in range(preds.shape[0]):
                p = preds[i, 0]
                g = gts[i, 0]
                for m in metrics:
                    per_sample[m].append(METRIC_FNS[m](p, g))

    summary = {}
    for m, vals in per_sample.items():
        arr = np.array([v for v in vals if not np.isnan(v)])
        summary[m] = {
            "mean": float(arr.mean()) if arr.size else float("nan"),
            "std":  float(arr.std()) if arr.size else float("nan"),
            "n":    int(arr.size),
        }
    summary["_per_sample"] = {"names": names, **per_sample}
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", choices=["isic", "drive", "kvasir"])
    p.add_argument("--split", default="test")
    p.add_argument("--out", default=None,
                   help="JSON path for per-sample metrics. Defaults to outputs/{ckpt}_{dataset}_{split}.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg["device"])

    # infer dataset from ckpt name if not provided
    if args.dataset is None:
        if "_isic_" in args.checkpoint.name:
            args.dataset = "isic"
        elif "_drive_" in args.checkpoint.name:
            args.dataset = "drive"
        elif "_kvasir" in args.checkpoint.name:
            args.dataset = "kvasir"
        else:
            raise SystemExit("--dataset required (can't infer from checkpoint)")

    model, kind = load_model(args.checkpoint, device)
    ds = build_dataset(args.dataset, cfg, args.split)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)

    metrics = cfg["eval"]["metrics"]
    summary = evaluate(model, kind, dl, device, metrics)

    print(f"\nResults on {args.dataset}/{args.split} ({kind}, ckpt={args.checkpoint.name}):")
    for m in metrics:
        s = summary[m]
        print(f"  {m:12s} {s['mean']:.4f} ± {s['std']:.4f}  (n={s['n']})")

    out = Path(args.out) if args.out else Path("outputs") / f"{args.checkpoint.stem}_{args.dataset}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
