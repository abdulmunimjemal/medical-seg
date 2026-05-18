"""Quick benchmark: how long is one SAM 2 train step at 1024 resolution?"""
import time
import torch
from src.models.sam2_adapter import SAM2Adapter, SAM2Config
from src.models.unet import dice_bce_loss

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.mps.empty_cache() if device == "mps" else None

cfg = SAM2Config(pretrained="models/sam-vit-base", lora_rank=8, prompt="bbox",
                 encoder_input_size=1024)
model = SAM2Adapter(cfg).to(device)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)

# Test different batch sizes at 256 input (Kvasir res, internally resized to 1024)
for B in [1, 2, 4]:
    try:
        x = torch.randn(B, 3, 256, 256, device=device)
        y = torch.zeros(B, 1, 256, 256, device=device)
        y[:, :, 50:200, 70:230] = 1.0
        # warmup
        for _ in range(2):
            opt.zero_grad()
            loss = dice_bce_loss(model(pixel_values=x, gt_mask=y), y)
            loss.backward(); opt.step()
        if device == "mps":
            torch.mps.synchronize()
        t = time.time()
        for _ in range(3):
            opt.zero_grad()
            loss = dice_bce_loss(model(pixel_values=x, gt_mask=y), y)
            loss.backward(); opt.step()
        if device == "mps":
            torch.mps.synchronize()
        dt = (time.time() - t) / 3
        print(f"batch={B}: {dt:.2f} sec/step")
    except Exception as e:
        print(f"batch={B}: FAILED {e}")
        break
