"""Gradio demo: U-Net vs SAM 2 + LoRA on polyp segmentation (Kvasir-SEG).

Usage:
    python -m src.demo.app
    python -m src.demo.app --unet checkpoints/unet_kvasir_v2_best.pt
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.data.transforms import build_eval_transform
from src.eval.metrics import dice, iou, load_model
from src.train.common import pick_device


# ---------- visualization ----------

def overlay(image: np.ndarray, mask: np.ndarray, color=(0, 220, 60), alpha=0.45) -> np.ndarray:
    out = image.astype(np.float32).copy()
    m = mask.astype(bool)
    for c in range(3):
        out[..., c] = np.where(m, (1 - alpha) * out[..., c] + alpha * color[c], out[..., c])
    return out.astype(np.uint8)


def contour_overlay(image: np.ndarray, mask: np.ndarray, color=(0, 220, 60), thickness: int = 2) -> np.ndarray:
    """Draw mask outline only (cleaner for comparison)."""
    import cv2
    out = image.copy()
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


# ---------- prompt helpers for SAM ----------

def mask_to_bbox(mask: np.ndarray) -> list[float] | None:
    """Get tight bbox from binary mask. Returns None if mask is empty."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def expand_bbox(bbox: list[float], pad: int, H: int, W: int) -> list[float]:
    x0, y0, x1, y1 = bbox
    return [max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)]


# ---------- core prediction ----------

class Demo:
    def __init__(self, unet_ckpt: Path | None, sam2_ckpt: Path | None, image_size: int):
        self.device = pick_device("mps")
        print(f"[demo] device {self.device}")
        self.image_size = image_size
        self.tf = build_eval_transform(image_size, "isic")

        self.models: dict[str, tuple[torch.nn.Module, str]] = {}
        if unet_ckpt and unet_ckpt.exists():
            m, kind = load_model(unet_ckpt, self.device)
            self.models["U-Net (from scratch)"] = (m, kind)
            print(f"[demo] loaded U-Net from {unet_ckpt}")
        if sam2_ckpt and sam2_ckpt.exists():
            m, kind = load_model(sam2_ckpt, self.device)
            self.models["SAM 2 + LoRA"] = (m, kind)
            print(f"[demo] loaded SAM 2 from {sam2_ckpt}")
        if not self.models:
            raise SystemExit("no checkpoints found — train models first")

    def _preprocess(self, pil_image: Image.Image):
        img_rgb = np.array(pil_image.convert("RGB"))
        H, W = img_rgb.shape[:2]
        t = self.tf(image=img_rgb, mask=np.zeros(img_rgb.shape[:2], dtype=np.uint8))
        x = t["image"].unsqueeze(0).float().to(self.device)
        return img_rgb, x, (H, W)

    def _resize_pred(self, pred: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
        H, W = target_size
        p = Image.fromarray(pred * 255).resize((W, H), Image.NEAREST)
        return (np.array(p) > 127).astype(np.uint8)

    def predict(self, pil_image: Image.Image, gt_mask: Image.Image | None, sam_prompt_pad: int = 10):
        if pil_image is None:
            return [], "Upload an image first."
        img_rgb, x, (H, W) = self._preprocess(pil_image)

        # If a GT is provided, derive a tight bbox in 256x256 space (matches x).
        sam_bbox = None
        if gt_mask is not None:
            g = np.array(gt_mask.convert("L").resize((self.image_size, self.image_size)))
            g_small = (g > 127).astype(np.uint8)
            bb = mask_to_bbox(g_small)
            if bb is not None:
                sam_bbox = expand_bbox(bb, sam_prompt_pad, self.image_size, self.image_size)

        results = {}
        with torch.no_grad():
            for name, (m, kind) in self.models.items():
                if kind == "unet":
                    logits = m(x)
                else:  # sam2
                    if sam_bbox is not None:
                        boxes = torch.tensor([sam_bbox], device=self.device).float()
                        logits = m(pixel_values=x, boxes=boxes)
                    else:
                        # no GT: degraded fallback = full-image bbox
                        boxes = torch.tensor([[0, 0, self.image_size - 1, self.image_size - 1]],
                                             device=self.device).float()
                        logits = m(pixel_values=x, boxes=boxes)
                pred_small = (torch.sigmoid(logits) > 0.5).cpu().numpy()[0, 0].astype(np.uint8)
                pred = self._resize_pred(pred_small, (H, W))
                results[name] = pred

        # gallery: original | (model overlays) | (GT if provided)
        gallery = [(Image.fromarray(img_rgb), "input")]
        for name, pred in results.items():
            ov = overlay(img_rgb, pred)
            caption = name
            if gt_mask is not None:
                g_full = np.array(gt_mask.convert("L").resize((W, H)))
                g_full = (g_full > 127).astype(np.uint8)
                d = dice(pred, g_full)
                i = iou(pred, g_full)
                caption = f"{name} — Dice {d:.3f} | IoU {i:.3f}"
            gallery.append((Image.fromarray(ov), caption))

        if gt_mask is not None:
            g_full = np.array(gt_mask.convert("L").resize((W, H)))
            g_full = (g_full > 127).astype(np.uint8)
            gt_ov = overlay(img_rgb, g_full, color=(255, 220, 0))
            gallery.append((Image.fromarray(gt_ov), "ground truth"))

        # status line
        if sam_bbox is not None:
            status = f"SAM bbox prompt (GT-derived): {[int(v) for v in sam_bbox]} (image is {self.image_size}x{self.image_size})"
        else:
            status = "No GT mask given — SAM falls back to full-image bbox (degraded)."
        return gallery, status


# ---------- sample picker ----------

def find_test_samples(kvasir_root: Path, k: int = 6) -> list[tuple[Path, Path]]:
    """Return (image, mask) pairs from the test split."""
    from src.data import KvasirDataset
    ds = KvasirDataset(str(kvasir_root), split="test", image_size=256)
    pairs = []
    for img_path in ds.images[:k]:
        pairs.append((img_path, ds.mask_dir / img_path.name))
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unet", type=Path, default=Path("checkpoints/unet_kvasir_best.pt"))
    p.add_argument("--sam2", type=Path, default=Path("checkpoints/sam2_kvasir_best.pt"))
    p.add_argument("--kvasir-root", type=Path, default=Path("data/kvasir"))
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    args = p.parse_args()

    demo = Demo(args.unet, args.sam2, args.image_size)

    samples = find_test_samples(args.kvasir_root, k=8) if args.kvasir_root.exists() else []
    sample_strs = [str(img) for img, _ in samples]
    img_to_mask = {str(img): str(mask) for img, mask in samples}

    def load_sample(sample_path: str):
        if not sample_path or sample_path not in img_to_mask:
            return None, None
        return Image.open(sample_path).convert("RGB"), Image.open(img_to_mask[sample_path]).convert("L")

    with gr.Blocks(title="Medical Segmentation — U-Net vs SAM 2") as ui:
        gr.Markdown(
            "# Medical Image Segmentation — U-Net vs SAM 2 + LoRA\n"
            "**Task:** polyp segmentation on Kvasir-SEG.\n"
            "**Models:**\n"
            "- **U-Net** — implemented from scratch, trained 25 epochs on Kvasir-SEG.\n"
            "- **SAM 2 + LoRA** — `facebook/sam-vit-base` with LoRA on the vision encoder; "
            "uses a bounding-box prompt (derived from the GT mask in this demo) and was fine-tuned for 3 epochs.\n\n"
            "Upload an image (and optionally a binary GT mask) — or pick a Kvasir test sample from the dropdown. "
            "When GT is provided, Dice/IoU are computed live and the SAM bbox prompt is derived from the GT."
        )
        with gr.Row():
            with gr.Column(scale=1):
                if samples:
                    sample_drop = gr.Dropdown(
                        choices=sample_strs, label="Or pick a Kvasir test sample",
                        value=None,
                    )
                inp_img = gr.Image(type="pil", label="Input image")
                inp_gt = gr.Image(type="pil", label="Ground-truth mask (optional, enables Dice/IoU + SAM bbox)")
                pad_slider = gr.Slider(0, 40, value=10, step=2,
                                       label="Bbox padding for SAM prompt (px, in 256x256 space)")
                btn = gr.Button("Segment", variant="primary")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Predictions", columns=2, rows=2, height=520)
                status = gr.Textbox(label="Status", interactive=False)

        if samples:
            sample_drop.change(fn=load_sample, inputs=sample_drop, outputs=[inp_img, inp_gt])
        btn.click(fn=demo.predict, inputs=[inp_img, inp_gt, pad_slider], outputs=[gallery, status])

    ui.launch(server_port=args.port, share=args.share, inbrowser=False)


if __name__ == "__main__":
    main()
