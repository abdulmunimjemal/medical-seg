"""Bench at smaller encoder input size."""
import time, torch
from src.models.sam2_adapter import SAM2Adapter, SAM2Config
from src.models.unet import dice_bce_loss
import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

device = "mps"
for enc_size in [512]:
    for B in [4, 8]:
        torch.mps.empty_cache()
        try:
            cfg = SAM2Config(pretrained="models/sam-vit-base", lora_rank=8, prompt="bbox",
                             encoder_input_size=enc_size)
            model = SAM2Adapter(cfg).to(device)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
            x = torch.randn(B, 3, 256, 256, device=device)
            y = torch.zeros(B, 1, 256, 256, device=device)
            y[:, :, 50:200, 70:230] = 1.0
            for _ in range(2):  # warmup
                opt.zero_grad()
                loss = dice_bce_loss(model(pixel_values=x, gt_mask=y), y)
                loss.backward(); opt.step()
            torch.mps.synchronize()
            t = time.time()
            for _ in range(3):
                opt.zero_grad()
                loss = dice_bce_loss(model(pixel_values=x, gt_mask=y), y)
                loss.backward(); opt.step()
            torch.mps.synchronize()
            dt = (time.time() - t) / 3
            print(f"enc={enc_size} batch={B}: {dt:.2f} sec/step")
            del model, opt, x, y
        except Exception as e:
            print(f"enc={enc_size} batch={B}: FAILED {str(e)[:80]}")
