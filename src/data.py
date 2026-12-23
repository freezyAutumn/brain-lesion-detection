"""Slice dataset shared by training, evaluation and XAI scripts."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config as C


def load_meta(split=None):
    meta = pd.read_csv(C.META_FILE, dtype={"patient_id": str})   # MS3SEG IDs like "001"
    if split is not None:
        meta = meta[meta.split == split].reset_index(drop=True)
    return meta


class SliceDataset(Dataset):
    """Returns (image[3,224,224] float32, label float32, row index).

    channels: indices into the stored 3-channel stack (0 FLAIR, 1 T1gd, 2 T2w).
    A single channel is repeated 3x so that ImageNet-pretrained backbones keep
    the same input shape (used for the single-sequence ablation).
    """

    def __init__(self, meta, augment=False, channels=(0, 1, 2), with_mask=False, with_seg=False):
        self.meta = meta.reset_index(drop=True)
        self.augment = augment
        self.channels = list(channels)
        self.with_mask = with_mask
        self.with_seg = with_seg   # return the multi-class label map (0-3) instead of the binary mask
        self._cache = {}  # per-worker cache of memory-mapped patient arrays

    def __len__(self):
        return len(self.meta)

    def _arrays(self, pid):
        if pid not in self._cache:
            self._cache[pid] = (
                np.load(C.SLICE_DIR / f"{pid}_img.npy", mmap_mode="r"),
                np.load(C.SLICE_DIR / f"{pid}_{'seg' if self.with_seg else 'mask'}.npy", mmap_mode="r"),
            )
        return self._cache[pid]

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        imgs, masks = self._arrays(r.patient_id)
        x = np.asarray(imgs[r.array_idx], dtype=np.float32)[self.channels]
        if len(self.channels) == 1:
            x = np.repeat(x, 3, axis=0)
        m = np.asarray(masks[r.array_idx])
        if self.augment:
            # light, label-preserving augmentation: left/right flip + intensity jitter
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
                m = m[:, ::-1]
            x = x * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.1, 0.1)
        x = torch.from_numpy(np.ascontiguousarray(x))
        y = torch.tensor(float(r.label))
        if self.with_mask or self.with_seg:
            return x, y, torch.from_numpy(np.ascontiguousarray(m)), i
        return x, y, i
