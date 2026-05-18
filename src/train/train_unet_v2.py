"""U-Net v2: Resize-only transforms, pure Dice loss, image 384, lr 5e-4."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.kvasir_v2 import KvasirDatasetV2
from src.models.unet import UNet, dice_loss
from src.train.common import EpochStats, dice_score, pick_device, save_checkpoint, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = pick_device("mps")
    print(f"[device] {device}  [args] {vars(args)}")

    train_ds = KvasirDatasetV2("data/kvasir", split="train", image_size=args.image_size)
    val_ds = KvasirDatasetV2("data/kvasir", split="val", image_size=args.image_size)
    print(f"[data] train={len(train_ds)} val={len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = UNet(in_ch=3, n_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_dice = -1.0
    ckpt_path = Path(args.ckpt_dir) / "unet_kvasir_v2_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = EpochStats()
        for batch in tqdm(train_dl, desc=f"epoch {epoch} train", leave=False):
            img = batch["image"].to(device)
            msk = batch["mask"].to(device)
            opt.zero_grad()
            logits = model(img)
            loss = dice_loss(logits, msk)
            loss.backward()
            opt.step()
            tr.update(loss.item(), dice_score(logits.detach(), msk), img.size(0))

        model.eval()
        va = EpochStats()
        with torch.no_grad():
            for batch in val_dl:
                img = batch["image"].to(device)
                msk = batch["mask"].to(device)
                logits = model(img)
                loss = dice_loss(logits, msk)
                va.update(loss.item(), dice_score(logits, msk), img.size(0))
        sched.step()

        tl, td = tr.avg()
        vl, vd = va.avg()
        print(f"epoch {epoch:03d} | train loss {tl:.4f} dice {td:.4f} | val loss {vl:.4f} dice {vd:.4f}")
        if vd > best_dice:
            best_dice = vd
            save_checkpoint(model, ckpt_path, extra={"epoch": epoch, "val_dice": vd,
                                                     "args": vars(args)})
            print(f"  ↳ new best val dice {vd:.4f} saved to {ckpt_path}")

    print(f"[done] best val dice {best_dice:.4f}")


if __name__ == "__main__":
    main()
