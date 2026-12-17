"""
coregister.py
=============
Aligns a Sentinel-1 IW scene (LR) to a Sentinel-1 SM scene (HR).
Outputs co-registered LR/HR numpy arrays ready for patch extraction.

Usage:
    python scripts/coregister.py

Reads from:  data/raw/sentinel1/finetune/IW/  and  .../SM/
Saves to:    data/processed/finetune/
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import zipfile
from pathlib import Path

IW_DIR  = Path("data/raw/sentinel1/finetune/IW")
SM_DIR  = Path("data/raw/sentinel1/finetune/SM")
OUT_DIR = Path("data/processed/finetune")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def find_tiff(folder):
    """Find the main GRD tiff inside an extracted Sentinel-1 folder."""
    for p in Path(folder).rglob("*.tiff"):
        if "measurement" in str(p):
            return p
    for p in Path(folder).rglob("*.tif"):
        return p
    return None

def extract_zip(zip_path, out_dir):
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)

def read_sar(tiff_path):
    """Read a SAR GRD file, convert to float, apply dB conversion."""
    with rasterio.open(tiff_path) as src:
        data    = src.read(1).astype(np.float32)
        profile = src.profile
        crs     = src.crs
        transform = src.transform
    # Convert DN to dB scale
    data = np.where(data > 0, 10 * np.log10(data + 1e-10), 0)
    # Normalise to [0, 1]
    data_min, data_max = data.min(), data.max()
    data = (data - data_min) / (data_max - data_min + 1e-10)
    return data.astype(np.float32), profile, crs, transform

def coregister_iw_to_sm(iw_data, iw_profile, iw_crs, iw_transform,
                         sm_data, sm_profile, sm_crs, sm_transform):
    """Reproject IW onto SM's coordinate grid."""
    iw_reprojected = np.zeros_like(sm_data)
    reproject(
        source      = iw_data,
        destination = iw_reprojected,
        src_transform  = iw_transform,
        src_crs        = iw_crs,
        dst_transform  = sm_transform,
        dst_crs        = sm_crs,
        resampling     = Resampling.bilinear
    )
    return iw_reprojected

def histogram_match(source, reference):
    """Match source histogram to reference for radiometric alignment."""
    src_flat = source.flatten()
    ref_flat = reference.flatten()
    src_sorted = np.sort(src_flat)
    ref_sorted = np.sort(ref_flat)
    # Interpolate
    matched = np.interp(src_flat,
                        np.linspace(0, 1, len(src_sorted)),
                        np.linspace(0, 1, len(ref_sorted)))
    return matched.reshape(source.shape).astype(np.float32)

def main():
    # Find zips
    iw_zips = list(IW_DIR.glob("*.zip"))
    sm_zips = list(SM_DIR.glob("*.zip"))

    if not iw_zips or not sm_zips:
        print("Place IW zip in data/raw/sentinel1/finetune/IW/")
        print("Place SM zip in data/raw/sentinel1/finetune/SM/")
        return

    # Extract
    print("Extracting IW scene...")
    iw_extract = IW_DIR / "extracted"
    extract_zip(iw_zips[0], iw_extract)

    print("Extracting SM scene...")
    sm_extract = SM_DIR / "extracted"
    extract_zip(sm_zips[0], sm_extract)

    # Find measurement tiffs
    iw_tiff = find_tiff(iw_extract)
    sm_tiff = find_tiff(sm_extract)
    print(f"IW tiff: {iw_tiff}")
    print(f"SM tiff: {sm_tiff}")

    # Read both
    print("Reading IW scene...")
    iw_data, iw_prof, iw_crs, iw_tr = read_sar(iw_tiff)

    print("Reading SM scene...")
    sm_data, sm_prof, sm_crs, sm_tr = read_sar(sm_tiff)

    # Co-register IW onto SM grid
    print("Co-registering IW to SM coordinate grid...")
    iw_coreg = coregister_iw_to_sm(
        iw_data, iw_prof, iw_crs, iw_tr,
        sm_data, sm_prof, sm_crs, sm_tr
    )

    # Histogram matching
    print("Histogram matching...")
    iw_matched = histogram_match(iw_coreg, sm_data)

    # Find overlapping region (both non-zero)
    mask = (iw_matched > 0.01) & (sm_data > 0.01)
    if mask.sum() == 0:
        print("ERROR: No overlap between IW and SM scenes.")
        print("Make sure both scenes cover the same area.")
        return

    # Save
    np.save(OUT_DIR / "iw_lr.npy", iw_matched)
    np.save(OUT_DIR / "sm_hr.npy", sm_data)
    np.save(OUT_DIR / "overlap_mask.npy", mask)

    print(f"\nDone.")
    print(f"IW (LR): {iw_matched.shape}")
    print(f"SM (HR): {sm_data.shape}")
    print(f"Saved to {OUT_DIR}")
    print(f"\nNext: run finetune_soan.py")

if __name__ == "__main__":
    main()