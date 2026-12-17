import numpy as np
import cv2
from pathlib import Path

# Paths
gray_path = Path("data/processed/pretrain/optical_gray/gray.npy")
lr_dir = Path("data/processed/pretrain/lr")
hr_dir = Path("data/processed/pretrain/hr")

lr_dir.mkdir(parents=True, exist_ok=True)
hr_dir.mkdir(parents=True, exist_ok=True)

# Load grayscale image
img = np.load(gray_path)

# ---------- SPECKLE NOISE ----------
# L = number of looks (higher = less noise)
L = 1  

noise = np.random.gamma(shape=L, scale=1.0/L, size=img.shape)
speckled = img * noise

# Clip to valid range
speckled = np.clip(speckled, 0, 1)

# ---------- CREATE HR TARGET ----------
# Upsample clean image ×2 (bicubic)
hr = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# Save
np.save(lr_dir / "lr_speckle.npy", speckled)
np.save(hr_dir / "hr_clean.npy", hr)

print("Synthetic SAR pair created:")
print("LR → speckled image")
print("HR → clean upsampled image")
