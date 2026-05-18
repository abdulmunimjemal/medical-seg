"""Augmentation pipelines for ISIC and DRIVE."""
from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_train_transform(image_size: int, dataset: str) -> A.Compose:
    ops = [
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.0, 0.05), rotate=(-15, 15), p=0.5),
    ]
    if dataset == "drive":
        # retinal: contrast-limited adaptive histogram equalization helps vessels pop
        ops.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.8))
    else:
        # ISIC: photometric jitter
        ops.append(A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5))

    ops.extend([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return A.Compose(ops)


def build_eval_transform(image_size: int, dataset: str) -> A.Compose:
    ops = [
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0),
    ]
    if dataset == "drive":
        ops.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))
    ops.extend([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return A.Compose(ops)
