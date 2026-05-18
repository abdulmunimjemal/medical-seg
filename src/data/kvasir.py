"""Kvasir-SEG — polyp segmentation. 1000 images + masks (matched by stem)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .transforms import build_eval_transform, build_train_transform


class KvasirDataset(Dataset):
    """Returns (image[3,H,W] float, mask[1,H,W] float in {0,1}).

    Kvasir-SEG layout:
        kvasir/Kvasir-SEG/
            ├── images/<name>.jpg
            └── masks/<name>.jpg
    No official split provided; we deterministically split by sorted filename
    into 80/10/10 train/val/test.
    """

    def __init__(self, root: str | Path, split: str, image_size: int = 256,
                 augment: bool | None = None, seed: int = 42):
        self.root = Path(root)
        seg_root = self.root / "Kvasir-SEG"
        if not seg_root.is_dir():
            # tolerate root pointing directly at Kvasir-SEG
            seg_root = self.root
        self.img_dir = seg_root / "images"
        self.mask_dir = seg_root / "masks"
        if not self.img_dir.is_dir():
            raise RuntimeError(f"Kvasir-SEG/images not found under {self.root}")

        all_imgs = sorted(p for p in self.img_dir.glob("*.jpg") if not p.name.startswith("."))
        if not all_imgs:
            raise RuntimeError(f"No images under {self.img_dir}")

        # deterministic split
        n = len(all_imgs)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        idx_train = order[:n_train]
        idx_val = order[n_train:n_train + n_val]
        idx_test = order[n_train + n_val:]

        if split == "train":
            self.images = [all_imgs[i] for i in idx_train]
        elif split == "val":
            self.images = [all_imgs[i] for i in idx_val]
        elif split == "test":
            self.images = [all_imgs[i] for i in idx_test]
        else:
            raise ValueError(f"unknown split {split!r}")

        do_aug = augment if augment is not None else (split == "train")
        # reuse ISIC-style transforms (photometric jitter is fine for endoscopy)
        self.transform = (
            build_train_transform(image_size, "isic") if do_aug
            else build_eval_transform(image_size, "isic")
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        mask_path = self.mask_dir / img_path.name   # same filename

        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 127).astype(np.uint8)

        out = self.transform(image=img, mask=mask)
        return {
            "image": out["image"].float(),
            "mask":  out["mask"].unsqueeze(0).float(),
            "name":  img_path.stem,
        }
