import numpy as np
from pathlib import Path
import random

# Paths
lr_path = Path("data/processed/pretrain/lr/lr_speckle.npy")
hr_path = Path("data/processed/pretrain/hr/hr_clean.npy")

out_lr = Path("data/patches/pretrain/lr")
out_hr = Path("data/patches/pretrain/hr")

out_lr.mkdir(parents=True, exist_ok=True)
out_hr.mkdir(parents=True, exist_ok=True)

# Load images
lr_img = np.load(lr_path)
hr_img = np.load(hr_path)

# Patch sizes
lr_size = 24
scale = 2
hr_size = lr_size * scale

num_patches = 1000  # start small; paper uses much more

h, w = lr_img.shape

for i in range(num_patches):
    x = random.randint(0, w - lr_size)
    y = random.randint(0, h - lr_size)

    lr_patch = lr_img[y:y+lr_size, x:x+lr_size]
    hr_patch = hr_img[y*scale:(y+lr_size)*scale,
                      x*scale:(x+lr_size)*scale]

    np.save(out_lr / f"lr_{i}.npy", lr_patch)
    np.save(out_hr / f"hr_{i}.npy", hr_patch)

print(f"{num_patches} LR–HR patch pairs extracted.")
