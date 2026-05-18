"""SAM 2 / MedSAM adapter with LoRA on the image encoder.

Implementation notes:
- We use HuggingFace `transformers` SamModel as the base (works on MPS).
  Swap to facebookresearch/segment-anything-2 if you want the official SAM 2 code.
- LoRA injected into attention projection layers via `peft`.
- Prompt: bounding box derived from the GT mask. Optionally point prompts.

For our scale (256x256, batch 4, rank 8 LoRA), peak memory on M4 Pro 24 GB is ~12 GB.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import SamModel, SamProcessor


@dataclass
class SAM2Config:
    pretrained: str = "facebook/sam-vit-base"   # MedSAM weights: "wanglab/medsam-vit-base"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    freeze_image_encoder: bool = False
    prompt: str = "bbox"   # "bbox" | "point" | "both"
    encoder_input_size: int = 1024   # SAM vision encoder pretrained on 1024x1024


class SAM2Adapter(nn.Module):
    """Wraps HF SamModel with LoRA on the vision encoder + bbox prompt generation."""

    def __init__(self, cfg: SAM2Config):
        super().__init__()
        self.cfg = cfg
        self.processor = SamProcessor.from_pretrained(cfg.pretrained)
        base = SamModel.from_pretrained(cfg.pretrained)

        # freeze everything; then either re-enable image encoder (full FT) or LoRA-tune it
        for p in base.parameters():
            p.requires_grad = False

        if not cfg.freeze_image_encoder:
            lora = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                # vision encoder attention modules
                target_modules=["qkv", "proj"],
            )
            base.vision_encoder = get_peft_model(base.vision_encoder, lora)

        # mask decoder is small — always train it
        for p in base.mask_decoder.parameters():
            p.requires_grad = True

        self.sam = base

    # ---------- prompt utilities ----------
    @staticmethod
    def mask_to_bbox(mask: torch.Tensor) -> torch.Tensor:
        """mask: [B,1,H,W] in {0,1} → bbox: [B,4] as (x_min, y_min, x_max, y_max) in pixels."""
        B, _, H, W = mask.shape
        boxes = torch.zeros(B, 4, device=mask.device)
        for i in range(B):
            m = mask[i, 0]
            ys, xs = torch.where(m > 0.5)
            if len(xs) == 0:
                boxes[i] = torch.tensor([0, 0, W - 1, H - 1], device=mask.device)
            else:
                boxes[i] = torch.tensor(
                    [xs.min(), ys.min(), xs.max(), ys.max()],
                    device=mask.device, dtype=torch.float,
                )
        return boxes

    @staticmethod
    def mask_to_centroid_point(mask: torch.Tensor) -> torch.Tensor:
        """mask: [B,1,H,W] → points: [B,1,2] (x, y)."""
        B = mask.shape[0]
        pts = torch.zeros(B, 1, 2, device=mask.device)
        for i in range(B):
            m = mask[i, 0]
            ys, xs = torch.where(m > 0.5)
            if len(xs) == 0:
                pts[i, 0] = torch.tensor([m.shape[1] // 2, m.shape[0] // 2], device=mask.device)
            else:
                pts[i, 0] = torch.tensor([xs.float().mean(), ys.float().mean()], device=mask.device)
        return pts

    # ---------- forward ----------
    def forward(self, pixel_values: torch.Tensor, gt_mask: torch.Tensor | None = None,
                boxes: torch.Tensor | None = None, points: torch.Tensor | None = None):
        """
        pixel_values: [B,3,H,W] already normalized by the processor.
        gt_mask: optional; used to derive prompts at training time.
        Returns logits [B,1,H,W] resized to input H,W.

        Internally resizes inputs to encoder_input_size (default 1024x1024) which is
        where SAM's vision encoder was trained. Prompts (bbox, points) get rescaled
        to match.
        """
        B, _, H, W = pixel_values.shape
        S = self.cfg.encoder_input_size

        # derive prompts from GT at the input resolution
        if boxes is None and self.cfg.prompt in ("bbox", "both"):
            assert gt_mask is not None, "need GT mask to derive bbox prompt"
            boxes = self.mask_to_bbox(gt_mask)
        if points is None and self.cfg.prompt in ("point", "both"):
            assert gt_mask is not None, "need GT mask to derive point prompt"
            points = self.mask_to_centroid_point(gt_mask)

        # resize image to encoder size; rescale prompts accordingly
        if (H, W) != (S, S):
            px = F.interpolate(pixel_values, size=(S, S), mode="bilinear", align_corners=False)
            sx = S / W
            sy = S / H
            if boxes is not None:
                boxes = boxes.clone()
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy
            if points is not None:
                points = points.clone()
                points[..., 0] *= sx
                points[..., 1] *= sy
        else:
            px = pixel_values

        kwargs = {"pixel_values": px, "multimask_output": False}
        if boxes is not None:
            kwargs["input_boxes"] = boxes.unsqueeze(1)  # [B, 1, 4]
        if points is not None:
            kwargs["input_points"] = points.unsqueeze(1)  # [B, 1, 1, 2]
            kwargs["input_labels"] = torch.ones(points.shape[0], 1, 1, device=points.device)

        out = self.sam(**kwargs)
        # out.pred_masks: [B, num_masks=1, num_outputs=1, h, w] (low-res, typically 256x256)
        low_res = out.pred_masks[:, 0, 0:1]  # [B,1,h,w]
        logits = F.interpolate(low_res, size=(H, W), mode="bilinear", align_corners=False)
        return logits

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
