"""DRIVE — retinal vessel segmentation. 20 train / 20 test images, 565x584."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import build_eval_transform, build_train_transform


class DRIVEDataset(Dataset):
    """Returns (image[3,H,W] float, mask[1,H,W] float in {0,1}). DRIVE is small so we use
    aggressive augmentation in training."""

    def __init__(self, root: str | Path, split: str, image_size: int = 512, augment: bool | None = None):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size

        if split == "train":
            base = self.root / "training"
        elif split in {"val", "test"}:
            base = self.root / "test"
        else:
            raise ValueError(f"unknown split {split!r}")

        self.img_dir = base / "images"
        self.mask_dir = base / "1st_manual"
        if not self.img_dir.is_dir():
            # some mirrors flatten the structure
            self.img_dir = base
            self.mask_dir = base

        self.images = sorted(self.img_dir.glob("*_training.tif")) or sorted(self.img_dir.glob("*_test.tif"))
        if not self.images:
            self.images = sorted(self.img_dir.glob("*.tif")) + sorted(self.img_dir.glob("*.png"))
        if not self.images:
            raise RuntimeError(f"No images under {self.img_dir}")

        do_aug = augment if augment is not None else (split == "train")
        self.transform = (
            build_train_transform(image_size, "drive") if do_aug
            else build_eval_transform(image_size, "drive")
        )

    def __len__(self) -> int:
        return len(self.images)

    def _mask_path(self, img_path: Path) -> Path:
        stem = img_path.stem.replace("_training", "").replace("_test", "")
        for cand in [
            self.mask_dir / f"{stem}_manual1.gif",
            self.mask_dir / f"{stem}_manual1.png",
            self.mask_dir / f"{stem}.png",
            self.mask_dir / f"{stem}.gif",
        ]:
            if cand.exists():
                return cand
        raise FileNotFoundError(f"no mask found for {img_path.name}")

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        mask_path = self._mask_path(img_path)

        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 127).astype(np.uint8)

        out = self.transform(image=img, mask=mask)
        return {
            "image": out["image"].float(),
            "mask":  out["mask"].unsqueeze(0).float(),
            "name":  img_path.stem,
        }
