import numpy as np
import rasterio
import cv2
import zipfile
import random
import os
from pathlib import Path

# ── CONFIG — matches your existing scripts exactly ─────────────────────────
PROJECT_ROOT   = Path(__file__).parent.parent   # sar_sr_project/
RAW_DIR        = PROJECT_ROOT / "data" / "raw" / "sentinel2"
CITY_OUT_DIR   = PROJECT_ROOT / "data" / "processed" / "cities"
FINAL_LR       = PROJECT_ROOT / "data" / "patches" / "pretrain" / "lr_all.npy"
FINAL_HR       = PROJECT_ROOT / "data" / "patches" / "pretrain" / "hr_all.npy"

PATCHES_PER_CITY = 500    # 500 × 44 cities = 22,000 total
LR_SIZE          = 24
SCALE            = 2
HR_SIZE          = LR_SIZE * SCALE
RAYLEIGH_SCALE   = 0.4    # same as your add_rayleigh_noise.py
MIN_STD          = 0.01   # skip blank patches
CROP             = 5000   # central crop to keep RAM manageable

# ── HELPERS — same logic as your existing scripts ──────────────────────────

def find_band(folder, band_code):
    """
    Find a JP2 band file. Handles both naming conventions:
      Old: T33TUL_..._B02.jp2
      New: T33TUL_..._B02_10m.jp2
    Searches recursively inside the .SAFE folder.
    """
    for p in Path(folder).rglob("*.jp2"):
        name = p.stem  # filename without extension
        if name.endswith(band_code) or name.endswith(f"{band_code}_10m"):
            return p
    return None


def load_band(folder, band_code):
    """Read a band, normalise to [0, 1]."""
    path = find_band(folder, band_code)
    if path is None:
        raise FileNotFoundError(
            f"Band {band_code} not found in {folder}\n"
            f"Files present: {[p.name for p in Path(folder).rglob('*.jp2')][:10]}"
        )
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
    # Sentinel-2 L2A values range 0–10000
    data = np.clip(data / 10000.0, 0.0, 1.0)
    return data


def central_crop(img, size):
    h, w = img.shape
    cy, cx = h // 2, w // 2
    half = size // 2
    return img[cy - half : cy + half, cx - half : cx + half]


def make_lr_hr_pair(gray):
    """
    Same logic as your add_rayleigh_noise.py, but corrected:
      HR = clean grayscale (the target the model tries to predict)
      LR = noisy + downsampled version (what the model receives as input)
    """
    # HR is the clean image — this is what we want to reconstruct
    hr = gray.copy()

    # Add Rayleigh noise to simulate SAR speckle
    noise = np.random.rayleigh(scale=RAYLEIGH_SCALE, size=gray.shape)
    noisy = np.clip(gray * noise, 0.0, 1.0)

    # Downsample noisy image by 2× to create LR input
    h, w = noisy.shape
    lr = cv2.resize(noisy, (w // SCALE, h // SCALE), interpolation=cv2.INTER_CUBIC)
    lr = np.clip(lr, 0.0, 1.0)

    return lr.astype(np.float32), hr.astype(np.float32)


def extract_patches(lr_img, hr_img, n_patches):
    """
    Same logic as your extract_patches.py but:
    - Returns arrays instead of saving individual files
    - Adds variance check to skip blank patches
    """
    lr_patches, hr_patches = [], []
    h_lr, w_lr = lr_img.shape
    attempts = 0
    max_attempts = n_patches * 10  # avoid infinite loop

    while len(lr_patches) < n_patches and attempts < max_attempts:
        attempts += 1

        x = random.randint(0, w_lr - LR_SIZE)
        y = random.randint(0, h_lr - LR_SIZE)

        lr_patch = lr_img[y : y + LR_SIZE, x : x + LR_SIZE]
        hr_patch = hr_img[y * SCALE : (y + LR_SIZE) * SCALE,
                          x * SCALE : (x + LR_SIZE) * SCALE]

        # Skip blank / featureless patches (same threshold as your code)
        if lr_patch.std() < MIN_STD or hr_patch.std() < MIN_STD:
            continue

        lr_patches.append(lr_patch)
        hr_patches.append(hr_patch)

    return np.array(lr_patches), np.array(hr_patches)


def get_safe_dir(extracted_path):
    """Find the .SAFE directory inside an extracted zip."""
    for item in Path(extracted_path).rglob("*.SAFE"):
        return item
    # Some zips don't use .SAFE — return the extracted root
    return extracted_path


# ── MAIN ───────────────────────────────────────────────────────────────────

def process_city(zip_path, city_dir):
    """Full pipeline for one city. Returns (lr_patches, hr_patches)."""

    extract_dir = city_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unzip
    print(f"    Extracting zip...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    # 2. Find .SAFE folder
    safe_dir = get_safe_dir(extract_dir)
    print(f"    Found scene: {safe_dir.name}")

    # 3. Load bands (same as your rgb_to_grayscale.py)
    print(f"    Reading B02, B03, B04...")
    b02 = load_band(safe_dir, "B02")
    b03 = load_band(safe_dir, "B03")
    b04 = load_band(safe_dir, "B04")

    # 4. Grayscale (same as your rgb_to_grayscale.py)
    # Note: your script uses band.max() normalisation — we use /10000 which is
    # more physically correct but produces same relative result
    gray = (b02 + b03 + b04) / 3.0
    gray = central_crop(gray, CROP)
    print(f"    Grayscale shape after crop: {gray.shape}")

    # 5. Make LR/HR pair (fixed version of your add_rayleigh_noise.py)
    lr_img, hr_img = make_lr_hr_pair(gray)
    print(f"    LR: {lr_img.shape}  HR: {hr_img.shape}")

    # 6. Extract patches (same logic as your extract_patches.py)
    print(f"    Extracting {PATCHES_PER_CITY} patches...")
    lr_patches, hr_patches = extract_patches(lr_img, hr_img, PATCHES_PER_CITY)
    print(f"    Got {len(lr_patches)} valid patch pairs.")

    return lr_patches, hr_patches


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CITY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_LR.parent.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(RAW_DIR.glob("*.zip"))

    if not zip_files:
        print(f"\nNo .zip files found in:\n  {RAW_DIR}")
        print("\nWhat to do:")
        print("  1. Go to https://dataspace.copernicus.eu")
        print("  2. Search for a city (e.g. 'Barcelona')")
        print("  3. Filter: Type=S2MSI2A, Cloud cover < 20%")
        print("  4. Download the .zip")
        print(f"  5. Put it in:  {RAW_DIR}")
        print("  6. Run this script again")
        return

    print(f"\nFound {len(zip_files)} scene(s) in {RAW_DIR}\n")

    all_lr, all_hr = [], []

    for zip_path in zip_files:
        city_name = zip_path.stem
        city_dir  = CITY_OUT_DIR / city_name
        done_flag = city_dir / "done.flag"

        # Load already-processed cities without reprocessing
        if done_flag.exists():
            print(f"[SKIP] {city_name} — already processed")
            all_lr.append(np.load(city_dir / "lr_patches.npy"))
            all_hr.append(np.load(city_dir / "hr_patches.npy"))
            continue

        print(f"\n[PROCESSING] {city_name}")
        city_dir.mkdir(parents=True, exist_ok=True)

        try:
            lr_patches, hr_patches = process_city(zip_path, city_dir)
        except Exception as e:
            print(f"  [ERROR] {e}")
            print(f"  Skipping {city_name}")
            continue

        if len(lr_patches) == 0:
            print(f"  [WARNING] No valid patches — skipping")
            continue

        # Save city-level patches
        np.save(city_dir / "lr_patches.npy", lr_patches)
        np.save(city_dir / "hr_patches.npy", hr_patches)
        done_flag.touch()
        print(f"  Saved {len(lr_patches)} pairs.\n")

        all_lr.append(lr_patches)
        all_hr.append(hr_patches)

    if not all_lr:
        print("Nothing processed.")
        return

    # Combine all cities
    combined_lr = np.concatenate(all_lr, axis=0)
    combined_hr = np.concatenate(all_hr, axis=0)

    np.save(FINAL_LR, combined_lr)
    np.save(FINAL_HR, combined_hr)

    print(f"\n{'='*55}")
    print(f"ALL DONE")
    print(f"Cities processed : {len(all_lr)}")
    print(f"Total LR patches : {combined_lr.shape}")
    print(f"Total HR patches : {combined_hr.shape}")
    print(f"Saved to:")
    print(f"  {FINAL_LR}")
    print(f"  {FINAL_HR}")
    print(f"{'='*55}")
    print(f"\nNext step: update dataset.py to load lr_all.npy / hr_all.npy")
    print(f"Then run: python scripts/train.py")


if __name__ == "__main__":
    main()