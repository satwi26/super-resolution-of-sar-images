import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from dataset import SARPretrainDataset
from model_soan import SOAN_SR


# -------------------------
# Load dataset
# -------------------------
dataset = SARPretrainDataset(
    lr_dir="data/patches/pretrain/lr",
    hr_dir="data/patches/pretrain/hr"
)

# -------------------------
# Load trained model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SOAN_SR(num_blocks=8).to(device)


# Explicit path + safe loading
state_dict = torch.load("model.pth", map_location=device)
model.load_state_dict(state_dict)
model.eval()

# -------------------------
# Metric containers
# -------------------------
psnr_model = []
ssim_model = []

psnr_bicubic = []
ssim_bicubic = []

# -------------------------
# Evaluation loop
# -------------------------
num_samples = 50  # small, controlled evaluation

for i in range(num_samples):
    lr, hr = dataset[i]

    lr = lr.unsqueeze(0).to(device)
    hr = hr.squeeze().numpy()

    with torch.no_grad():
        sr = model(lr).squeeze().cpu().numpy()

    # Bicubic baseline
    bicubic = torch.nn.functional.interpolate(
        lr, scale_factor=2, mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy()

    # ---- Model metrics ----
    psnr_model.append(psnr(hr, sr, data_range=1.0))
    ssim_model.append(
        ssim(hr, sr, data_range=1.0, win_size=7)
    )

    # ---- Bicubic metrics ----
    mse_bicubic = np.mean((hr - bicubic) ** 2)

    # Skip degenerate PSNR cases
    if mse_bicubic > 0:
        psnr_bicubic.append(psnr(hr, bicubic, data_range=1.0))

    ssim_bicubic.append(
        ssim(hr, bicubic, data_range=1.0, win_size=7)
    )

# -------------------------
# Report results
# -------------------------
print("===== AVERAGE METRICS (Synthetic Pretraining Evaluation) =====")
print(f"Model PSNR: {np.mean(psnr_model):.2f} dB")
print(f"Model SSIM: {np.mean(ssim_model):.4f}")

print("---- Bicubic baseline ----")
print(f"Bicubic PSNR (valid samples only): {np.mean(psnr_bicubic):.2f} dB")
print(f"Bicubic SSIM: {np.mean(ssim_bicubic):.4f}")
