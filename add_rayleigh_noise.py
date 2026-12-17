import numpy as np
import cv2
from pathlib import Path

# Paths
gray_path = Path("data/processed/pretrain/optical_gray/gray.npy")
lr_dir = Path("data/processed/pretrain/lr_rayleigh")
hr_dir = Path("data/processed/pretrain/hr_rayleigh")

lr_dir.mkdir(parents=True, exist_ok=True)
hr_dir.mkdir(parents=True, exist_ok=True)

# Load grayscale image
img = np.load(gray_path)

# ---------- RAYLEIGH NOISE ----------
scale = 0.4  # controls noise strength
noise = np.random.rayleigh(scale=scale, size=img.shape)

rayleigh_noisy = img * noise
rayleigh_noisy = np.clip(rayleigh_noisy, 0, 1)

# ---------- HR TARGET ----------
hr = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# Save
np.save(lr_dir / "lr_rayleigh.npy", rayleigh_noisy)
np.save(hr_dir / "hr_clean.npy", hr)

print("Rayleigh-based synthetic SAR pair created.")
