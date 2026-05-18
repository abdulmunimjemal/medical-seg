"""Smoke test SAM 2 adapter using locally cached weights at 256x256 (Kvasir-style)."""
import torch
from src.models.sam2_adapter import SAM2Adapter, SAM2Config
from src.models.unet import dice_bce_loss

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")

cfg = SAM2Config(
    pretrained="models/sam-vit-base",
    lora_rank=8,
    prompt="bbox",
    encoder_input_size=1024,
)
model = SAM2Adapter(cfg).to(device)
print(f"trainable params: {model.trainable_parameter_count():,}")

# Pass small 256x256 input — adapter resizes internally to encoder_input_size
B = 1
H = W = 256
x = torch.randn(B, 3, H, W, device=device)
y = torch.zeros(B, 1, H, W, device=device)
y[:, :, 50:200, 70:230] = 1.0

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
for step in range(2):
    opt.zero_grad()
    logits = model(pixel_values=x, gt_mask=y)
    loss = dice_bce_loss(logits, y)
    loss.backward()
    opt.step()
    print(f"step {step}: logits {tuple(logits.shape)} loss {loss.item():.4f}")

print("[OK]")
