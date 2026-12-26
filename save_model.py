
from pathlib import Path
import torch
import timm

# Lokasi penyimpanan bobot model
WEIGHTS_DIR = Path("weights")
WEIGHTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = WEIGHTS_DIR / "dinov2_vit_small_pretrained.pth"

print("Memuat model DINOv2 pretrained...")

model = timm.create_model(
    "vit_small_patch14_dinov2.lvd142m",
    pretrained=True,
    num_classes=0,
    img_size=224
)

model.eval()

print("Menyimpan bobot model...")

torch.save(model.state_dict(), MODEL_PATH)

print(f"Bobot model berhasil disimpan: {MODEL_PATH}")
print(f"Ukuran file: {MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB")
