"""
evaluate_all.py
===============
Final evaluation comparing all three approaches:
  1. Bicubic baseline
  2. SOAN pretrained
  3. SOAN fine-tuned
  4. SRGAN (if trained)

Usage (run from project root):
    python scripts/evaluate_all.py

Saves: results/final_comparison.png
       results/final_metrics.csv
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import zoom
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from dataset import SARPretrainDataset
from model_soan import SOAN_SR
from srgan import SRGANGenerator

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
NUM_TEST    = 200    # patches to evaluate on
NUM_VIS     = 4      # patches to show in visual grid

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
dataset  = SARPretrainDataset(
    lr_path="data/patches/pretrain/lr_all.npy",
    hr_path="data/patches/pretrain/hr_all.npy"
)
# Use last NUM_TEST patches as test set (never seen during pretraining)
test_start   = len(dataset) - NUM_TEST
test_indices = list(range(test_start, len(dataset)))

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
def load_soan(path):
    m = SOAN_SR(num_blocks=8).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
    m.eval()
    return m

def load_srgan(path):
    m = SRGANGenerator().to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=False))
    m.eval()
    return m

models = {}

if Path("model.pth").exists():
    models["SOAN pretrained"] = load_soan("model.pth")
    print("Loaded SOAN pretrained")

if Path("model_finetuned.pth").exists():
    models["SOAN fine-tuned"] = load_soan("model_finetuned.pth")
    print("Loaded SOAN fine-tuned")

if Path("model_srgan.pth").exists():
    models["SRGAN"] = load_srgan("model_srgan.pth")
    print("Loaded SRGAN")

if not models:
    print("No model files found. Run train.py first.")
    exit()

# ── METRICS ───────────────────────────────────────────────────────────────────
results = {"Bicubic": {"psnr": [], "ssim": []}}
for name in models:
    results[name] = {"psnr": [], "ssim": []}

print(f"\nEvaluating on {NUM_TEST} test patches...")

with torch.no_grad():
    for idx in test_indices:
        lr, hr = dataset[idx]
        hr_np  = hr.squeeze().numpy()

        # Bicubic
        bic = zoom(lr.squeeze().numpy(), 2.0, order=3)
        results["Bicubic"]["psnr"].append(psnr(hr_np, bic,  data_range=1.0))
        results["Bicubic"]["ssim"].append(ssim(hr_np, bic,  data_range=1.0, win_size=7))

        # Each model
        inp = lr.unsqueeze(0).to(DEVICE)
        for name, model in models.items():
            pred = model(inp).squeeze().cpu().numpy()
            results[name]["psnr"].append(psnr(hr_np, pred, data_range=1.0))
            results[name]["ssim"].append(ssim(hr_np, pred, data_range=1.0, win_size=7))

# ── PRINT TABLE ───────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"{'Method':<22} {'PSNR (dB)':>12} {'SSIM':>10}")
print(f"{'-'*50}")
for method, vals in results.items():
    p = np.mean(vals["psnr"])
    s = np.mean(vals["ssim"])
    print(f"{method:<22} {p:>12.3f} {s:>10.4f}")
print(f"{'='*50}")

# ── SAVE CSV ──────────────────────────────────────────────────────────────────
csv_path = RESULTS_DIR / "final_metrics.csv"
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Method", "PSNR", "SSIM"])
    for method, vals in results.items():
        w.writerow([method,
                    round(np.mean(vals["psnr"]), 3),
                    round(np.mean(vals["ssim"]), 4)])
print(f"\nMetrics saved to {csv_path}")

# ── VISUAL COMPARISON ─────────────────────────────────────────────────────────
method_names = ["Bicubic"] + list(models.keys()) + ["HR Ground Truth"]
n_cols = len(method_names)
n_rows = NUM_VIS

vis_indices = np.linspace(test_start, len(dataset) - 1, NUM_VIS, dtype=int)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.5 * n_rows))
if n_rows == 1:
    axes = axes[np.newaxis, :]

for row, idx in enumerate(vis_indices):
    lr, hr = dataset[idx]
    hr_np  = hr.squeeze().numpy()
    lr_np  = lr.squeeze().numpy()

    bic    = zoom(lr_np, 2.0, order=3)
    inp    = lr.unsqueeze(0).to(DEVICE)

    images = [bic]
    with torch.no_grad():
        for model in models.values():
            images.append(model(inp).squeeze().cpu().numpy())
    images.append(hr_np)

    for col, (img, name) in enumerate(zip(images, method_names)):
        ax = axes[row][col]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if row == 0:
            ax.set_title(name, fontsize=11, fontweight="bold")

plt.suptitle("SAR Super-Resolution — Final Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()

save_path = RESULTS_DIR / "final_comparison.png"
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Visual saved to {save_path}")