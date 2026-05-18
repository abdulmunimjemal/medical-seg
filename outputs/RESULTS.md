# Medical Image Segmentation — Results

**Dataset:** Kvasir-SEG (polyp segmentation, 1000 images: 800 train / 100 val / 100 test)
**Hardware:** MacBook M4 Pro, 24 GB unified memory, MPS backend
**Date:** 2026-05-18

## Headline comparison (test split, n=100)

| Model | Dice ↑ | IoU ↑ | Hausdorff-95 ↓ | Sensitivity ↑ | Specificity ↑ |
|---|---|---|---|---|---|
| U-Net v1 (256, Dice+BCE)        | 0.584 ± 0.270 | 0.461 ± 0.260 | 56.91 | 0.717 | 0.936 |
| U-Net v2 (384, pure Dice)        | 0.579 ± 0.220 | 0.440 ± 0.213 | 106.71 *(†)* | 0.715 | 0.923 |
| **SAM 2 + LoRA (bbox prompt)**  | **0.949 ± 0.050** | **0.907 ± 0.078** | **8.95** | **0.951** | **0.991** |

*(†) Hausdorff-95 is in pixels; v2's eval runs at 384², so multiply v1's by 384/256
≈ 1.5 to compare like-for-like → ~85 vs 107. Even on the same scale, v2 is
**not** materially better, and on some metrics slightly worse.*

## Training summary

### U-Net (from scratch)
- 31M parameters
- Image size: 256x256
- Batch 16, AdamW, lr 1e-3, cosine schedule
- Loss: 0.5 Dice + 0.5 BCE
- 25 epochs trained, best val Dice **0.5475** at epoch 17
- Wall clock: ~25 min on M4 Pro MPS

### SAM 2 + LoRA
- Base: `facebook/sam-vit-base`, 90M frozen + 4.5M LoRA-trainable
- LoRA rank 8 on vision encoder attention (qkv, proj)
- Mask decoder fully trainable
- Encoder input: 1024x1024 (Kvasir images upsampled in-adapter)
- Bbox prompt derived from GT mask
- Batch 1, AdamW, lr 2e-4
- 3 epochs trained, best val Dice **0.9206** at epoch 3
- Wall clock: ~50 min on M4 Pro MPS

## U-Net ablation (v1 vs v2)

To check whether the v1 U-Net result was limited by augmentation choices or loss
design, we trained a second U-Net (**v2**) with:
- **Resize** instead of `LongestMaxSize + PadIfNeeded` (no black borders).
- **384²** input instead of 256².
- **Pure Dice loss** instead of 0.5×Dice + 0.5×BCE.
- LR 5e-4 (half of v1), 30 epochs, batch 8.

**Result:** Dice 0.579 vs v1's 0.584 — statistically indistinguishable. Training
curves were noticeably **smoother** (fewer val-Dice dips epoch-to-epoch) but the
final test number did not improve.

**Interpretation:** the bottleneck is the from-scratch U-Net architecture and
its lack of pretrained features — not the loss function or augmentation pipeline.
This strengthens the project's central claim: the **+0.37 Dice gap** to SAM 2 is
not a tuning failure; it's the value of pretrained vision features.

## Key observations

1. **Foundation models with strong prompts dominate.** Going from a from-scratch U-Net to a LoRA-adapted SAM 2 with bbox prompts gives **+0.37 absolute Dice** on Kvasir-SEG test.

2. **Boundary precision is the biggest gap.** Hausdorff-95 drops from 57 → 9 pixels. The U-Net produces fuzzy boundaries; SAM 2 produces near-pixel-accurate ones.

3. **Sensitivity gain (+24 pts) > specificity gain (+5 pts).** U-Net under-segments (misses polyp pixels) more than it over-segments. SAM 2 fixes both, but recall is where the lift is largest.

4. **Parameter efficiency**: SAM 2 + LoRA trains *fewer* parameters (4.5M trainable) than the from-scratch U-Net (31M), yet far outperforms it. The pretraining prior dominates.

5. **Strong-prompt caveat**: The bbox prompt is derived from the ground-truth mask. This is a controlled-prompt setting, not a clinical-grade evaluation. In practice the bbox would come from a detector (or human click), introducing additional error.

## Generated artifacts

- `checkpoints/unet_kvasir_best.pt` (118 MB) — U-Net v1 weights
- `checkpoints/sam2_kvasir_best.pt` (359 MB) — SAM 2 + LoRA weights
- `outputs/unet_kvasir_best_kvasir_test.json` — per-sample U-Net metrics
- `outputs/sam2_kvasir_best_kvasir_test.json` — per-sample SAM 2 metrics
- `outputs/results_table.md` — auto-built comparison table
- `outputs/unet_train.log`, `outputs/sam2_train.log` — training logs
