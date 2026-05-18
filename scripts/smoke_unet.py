"""Smoke test U-Net on a synthetic batch."""
import torch
from src.models.unet import UNet, dice_bce_loss

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {device}")

model = UNet(in_ch=3, n_classes=1).to(device)
x = torch.randn(2, 3, 256, 256, device=device)
y = torch.randint(0, 2, (2, 1, 256, 256), device=device).float()

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(3):
    opt.zero_grad()
    logits = model(x)
    loss = dice_bce_loss(logits, y)
    loss.backward()
    opt.step()
    print(f"step {step}: logits {tuple(logits.shape)} loss {loss.item():.4f}")

print(f"params: {sum(p.numel() for p in model.parameters()):,}")
print("[OK]")
