"""Kvasir-SEG with v2 transforms (no padding borders, pure resize)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .transforms_v2 import build_eval_transform_v2, build_train_transform_v2


class KvasirDatasetV2(Dataset):
    def __init__(self, root: str | Path, split: str, image_size: int = 384,
                 augment: bool | None = None, seed: int = 42):
        self.root = Path(root)
        seg_root = self.root / "Kvasir-SEG"
        if not seg_root.is_dir():
            seg_root = self.root
        self.img_dir = seg_root / "images"
        self.mask_dir = seg_root / "masks"

        all_imgs = sorted(p for p in self.img_dir.glob("*.jpg") if not p.name.startswith("."))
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
            raise ValueError(split)

        do_aug = augment if augment is not None else (split == "train")
        self.transform = (build_train_transform_v2(image_size) if do_aug
                          else build_eval_transform_v2(image_size))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        mask_path = self.mask_dir / img_path.name
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
        out = self.transform(image=img, mask=mask)
        return {"image": out["image"].float(), "mask": out["mask"].unsqueeze(0).float(),
                "name": img_path.stem}
