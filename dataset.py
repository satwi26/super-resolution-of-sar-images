"""
dataset.py  (updated version)
==============================
Replaces your original dataset.py.
Reads lr_all.npy and hr_all.npy (combined arrays from scale_to_44_cities.py)
instead of thousands of individual files.

Your train.py import stays exactly the same:
    from dataset import SARPretrainDataset
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class SARPretrainDataset(Dataset):
    def __init__(self, lr_path=None, hr_path=None,
                 lr_dir=None, hr_dir=None):
        """
        Two ways to initialise:

        1. Combined arrays (new — use this after running scale_to_44_cities.py):
            dataset = SARPretrainDataset(
                lr_path="data/patches/pretrain/lr_all.npy",
                hr_path="data/patches/pretrain/hr_all.npy"
            )

        2. Individual files (old — keeps your original code working):
            dataset = SARPretrainDataset(
                lr_dir="data/patches/pretrain/lr",
                hr_dir="data/patches/pretrain/hr"
            )
        """
        if lr_path is not None and hr_path is not None:
            # Fast path — load everything into memory at once
            self.lr = np.load(lr_path)   # shape: (N, 24, 24)
            self.hr = np.load(hr_path)   # shape: (N, 48, 48)
            assert len(self.lr) == len(self.hr), \
                f"LR/HR count mismatch: {len(self.lr)} vs {len(self.hr)}"
            self._mode = "array"

        elif lr_dir is not None and hr_dir is not None:
            # Original mode — individual files
            self.lr_files = sorted(Path(lr_dir).glob("*.npy"))
            self.hr_files = sorted(Path(hr_dir).glob("*.npy"))
            assert len(self.lr_files) == len(self.hr_files), \
                "LR and HR patch counts do not match"
            self._mode = "files"

        else:
            raise ValueError(
                "Pass either (lr_path, hr_path) or (lr_dir, hr_dir)"
            )

    def __len__(self):
        if self._mode == "array":
            return len(self.lr)
        return len(self.lr_files)

    def __getitem__(self, idx):
        if self._mode == "array":
            lr = self.lr[idx].astype(np.float32)
            hr = self.hr[idx].astype(np.float32)
        else:
            lr = np.load(self.lr_files[idx]).astype(np.float32)
            hr = np.load(self.hr_files[idx]).astype(np.float32)

        # [1, H, W] — same as your original
        lr = torch.from_numpy(lr).unsqueeze(0)
        hr = torch.from_numpy(hr).unsqueeze(0)
        return lr, hr