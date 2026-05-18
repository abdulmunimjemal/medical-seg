"""ISIC 2018 Task 1 — lesion segmentation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import build_eval_transform, build_train_transform


class ISICDataset(Dataset):
    """Skin-lesion segmentation. Returns (image[C,H,W] float, mask[1,H,W] float in {0,1})."""

    SPLITS = {
        "train": ("train_images", "train_masks"),
        "val":   ("val_images",   "val_masks"),
        "test":  ("test_images",  "test_masks"),
    }

    def __init__(self, root: str | Path, split: str, image_size: int = 256, augment: bool | None = None):
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {list(self.SPLITS)}, got {split!r}")
        self.root = Path(root)
        self.split = split
        self.image_size = image_size

        img_dir_name, mask_dir_name = self.SPLITS[split]
        self.img_dir = self._resolve(self.root / img_dir_name)
        self.mask_dir = self._resolve(self.root / mask_dir_name)

        self.images = sorted(p for p in self.img_dir.glob("*.jpg") if not p.name.startswith("."))
        if not self.images:
            raise RuntimeError(f"No .jpg files under {self.img_dir}")

        do_aug = augment if augment is not None else (split == "train")
        self.transform = (
            build_train_transform(image_size, "isic") if do_aug
            else build_eval_transform(image_size, "isic")
        )

    @staticmethod
    def _resolve(p: Path) -> Path:
        """Some zips extract with a nested folder; find the deepest dir containing images."""
        if any(p.glob("*.jpg")) or any(p.glob("*.png")):
            return p
        for child in p.iterdir():
            if child.is_dir():
                return ISICDataset._resolve(child)
        return p

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        mask_path = self.mask_dir / (img_path.stem + "_segmentation.png")

        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 127).astype(np.uint8)

        out = self.transform(image=img, mask=mask)
        image = out["image"].float()
        mask_t = out["mask"].unsqueeze(0).float()
        return {
            "image": image,
            "mask": mask_t,
            "name": img_path.stem,
        }
