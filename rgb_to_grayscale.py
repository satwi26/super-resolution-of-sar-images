import rasterio
import numpy as np
from pathlib import Path

rgb_dir = Path("data/processed/pretrain/optical_rgb")
out_dir = Path("data/processed/pretrain/optical_gray")
out_dir.mkdir(parents=True, exist_ok=True)

b02 = rasterio.open(next(rgb_dir.glob("*B02_10m.jp2"))).read(1)
b03 = rasterio.open(next(rgb_dir.glob("*B03_10m.jp2"))).read(1)
b04 = rasterio.open(next(rgb_dir.glob("*B04_10m.jp2"))).read(1)

b02 = b02 / b02.max()
b03 = b03 / b03.max()
b04 = b04 / b04.max()

gray = (b02 + b03 + b04) / 3.0

np.save(out_dir / "gray.npy", gray)

print("Grayscale image saved.")
