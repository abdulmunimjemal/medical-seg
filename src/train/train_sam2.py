"""Train SAM 2 / MedSAM with LoRA on ISIC or DRIVE.

Usage:
    python -m src.train.train_sam2 --dataset isic
    python -m src.train.train_sam2 --dataset isic --pretrained wanglab/medsam-vit-base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data import DRIVEDataset, ISICDataset, KvasirDataset
from src.models.sam2_adapter import SAM2Adapter, SAM2Config
from src.models.unet import dice_bce_loss
from src.train.common import EpochStats, dice_score, load_config, pick_device, save_checkpoint, set_seed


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["isic", "drive", "kvasir"], required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--pretrained", default="models/sam-vit-base",
                   help="Local path or HF repo id. Use wanglab/medsam-vit-base for MedSAM weights.")
    p.add_argument("--encoder-input-size", type=int, default=1024,
                   help="SAM encoder input size (default 1024). Lower = faster/less memory.")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = pick_device(cfg["device"])
    print(f"[device] {device}")

    tcfg = cfg["train"]["sam2"]

    sam_cfg = SAM2Config(
        pretrained=args.pretrained,
        lora_rank=tcfg["lora_rank"],
        lora_alpha=tcfg["lora_alpha"],
        lora_dropout=tcfg["lora_dropout"],
        freeze_image_encoder=tcfg["freeze_image_encoder"],
        prompt=tcfg["prompt"],
        encoder_input_size=args.encoder_input_size,
    )
    model = SAM2Adapter(sam_cfg).to(device)
    print(f"[trainable params] {model.trainable_parameter_count():,}")

    train_ds = build_dataset(args.dataset, cfg, "train")
    if args.dataset == "drive":
        n_val = max(2, len(train_ds) // 5)
        train_ds, val_ds = random_split(train_ds, [len(train_ds) - n_val, n_val],
                                        generator=torch.Generator().manual_seed(cfg["seed"]))
    else:
        val_ds = build_dataset(args.dataset, cfg, "val")

    tcfg = dict(tcfg)
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg["batch_size"] = args.batch_size
    print(f"[train cfg] {tcfg}")
    print(f"[data] train={len(train_ds)} val={len(val_ds)}")
    train_dl = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=tcfg["batch_size"], shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["epochs"])

    best_dice = -1.0
    ckpt_path = Path(args.ckpt_dir) / f"sam2_{args.dataset}_best.pt"

    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        tr = EpochStats()
        for batch in tqdm(train_dl, desc=f"epoch {epoch} train", leave=False):
            img = batch["image"].to(device)
            msk = batch["mask"].to(device)
            opt.zero_grad()
            logits = model(pixel_values=img, gt_mask=msk)
            loss = dice_bce_loss(logits, msk)
            loss.backward()
            opt.step()
            tr.update(loss.item(), dice_score(logits.detach(), msk), img.size(0))

        model.eval()
        va = EpochStats()
        with torch.no_grad():
            for batch in val_dl:
                img = batch["image"].to(device)
                msk = batch["mask"].to(device)
                logits = model(pixel_values=img, gt_mask=msk)
                loss = dice_bce_loss(logits, msk)
                va.update(loss.item(), dice_score(logits, msk), img.size(0))

        sched.step()
        tl, td = tr.avg()
        vl, vd = va.avg()
        print(f"epoch {epoch:03d} | train loss {tl:.4f} dice {td:.4f} | val loss {vl:.4f} dice {vd:.4f}")

        if vd > best_dice:
            best_dice = vd
            save_checkpoint(model, ckpt_path, extra={"epoch": epoch, "val_dice": vd, "config": cfg,
                                                     "pretrained": args.pretrained,
                                                     "encoder_input_size": args.encoder_input_size})
            print(f"  ↳ new best val dice {vd:.4f} saved to {ckpt_path}")

    print(f"[done] best val dice {best_dice:.4f}")


if __name__ == "__main__":
    main()
