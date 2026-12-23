"""Phase 6.2 - occlusion sensitivity, 4 settings, DenseNet-121 and ConvNeXt-Tiny.

  Baseline : square 16x16,          stride 8 (50% overlap), fill 0
  Exp A    : circle r=8 (diam. 16), stride 8 (50% overlap), fill 0
  Exp B    : circle r=8,            stride 4 (75% overlap), fill 0
  Exp C    : circle r=8,            stride 4 (75% overlap), fill = per-image brain mean of each channel

Map = sum over patches of delta_p (p_original - p_occluded) on the covered pixels, divided
by how many patches covered each pixel (count_map), so overlap does not bias the map.
All patches of one slice run as batched forward passes.

Scored on BraTS TEST slices with a whole-tumour lesion < 200 px (and the < 50 px subset):
Hit, Dice (map >= 0.5), energy-in-mask, pixel-level saliency AUC, centroid distance, ms / slice.

Run:  python src/occlusion_ablation.py densenet121 convnext_tiny
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import config as C
from data import SliceDataset, load_meta
from evaluate import load_ckpt
from xai_regions import centroid_dist, region_masks, score

SETTINGS = {"Square 16, s8, fill 0": ("square", 8, "zero"),
            "Circle r8, s8, fill 0": ("circle", 8, "zero"),
            "Circle r8, s4, fill 0": ("circle", 4, "zero"),
            "Circle r8, s4, fill mean": ("circle", 4, "mean")}
SIZE = 16
MAX_AREA = 200
BATCH = 256


def patch_masks(shape, stride, n=C.IMG_SIZE, size=SIZE, device="cuda"):
    """(P, n, n) bool: one occluder per position."""
    yy, xx = np.mgrid[:size, :size]
    k = np.ones((size, size), bool) if shape == "square" else \
        (yy - (size - 1) / 2) ** 2 + (xx - (size - 1) / 2) ** 2 <= (size / 2) ** 2
    pos = range(0, n - size + 1, stride)
    m = np.zeros((len(pos) ** 2, n, n), bool)
    for i, (y, x) in enumerate((y, x) for y in pos for x in pos):
        m[i, y:y + size, x:x + size] = k
    return torch.from_numpy(m).to(device)


@torch.no_grad()
def occlusion_map(model, x, masks, fill):
    """x (3, H, W) on GPU; fill (3,) -> non-negative map (H, W), not yet normalised."""
    def prob(b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(model(b).float().squeeze(1))
    p0 = prob(x[None])
    sal = torch.zeros(x.shape[1:], device=x.device)
    for i in range(0, len(masks), BATCH):
        m = masks[i:i + BATCH]
        xb = torch.where(m[:, None], fill[None, :, None, None], x[None])
        d = p0 - prob(xb)                                   # drop of the lesion probability
        sal += (d[:, None, None] * m).sum(0)
    count = masks.sum(0).float()
    return (sal / count.clamp(min=1)).clamp(min=0)


def fill_value(x, brain, kind):
    if kind == "zero":
        return torch.zeros(3, device=x.device)
    return torch.stack([x[c][brain].mean() for c in range(3)])


def normalise(m, brain_np):
    m = m.cpu().numpy() * brain_np
    return m / (m.max() + 1e-8)


def saliency_auc(m, mask, brain):
    y = mask[brain] > 0
    return float(roc_auc_score(y, m[brain])) if 0 < y.sum() < y.size else np.nan


def main():
    runs = sys.argv[1:] or ["densenet121", "convnext_tiny"]
    meta = load_meta("test")
    small = meta[(meta.label == 1) & (meta.lesion_area < MAX_AREA)].reset_index(drop=True)
    masks = {k: patch_masks(sh, st) for k, (sh, st, _) in SETTINGS.items()}
    print({k: len(v) for k, v in masks.items()}, "patches per slice;", len(small), "slices", flush=True)
    out_all = []
    for run in runs:
        model, ck = load_ckpt(run)
        model.float().to(memory_format=torch.channels_last)
        ds = SliceDataset(small, channels=ck["channels"], with_seg=True)
        rows = []
        for i in range(len(ds)):
            x, _, seg, _ = ds[i]
            x = x.cuda()
            brain_t = x.abs().sum(0) > 0
            brain = brain_t.cpu().numpy()
            wt = region_masks(seg.numpy())["WT"]
            for name, (_, _, fk) in SETTINGS.items():
                torch.cuda.synchronize(); t0 = time.time()
                m = occlusion_map(model, x, masks[name], fill_value(x, brain_t, fk))
                torch.cuda.synchronize(); ms = (time.time() - t0) * 1000
                m = normalise(m, brain)
                h, e, d = score(m, wt)
                rows.append(dict(row=i, config=name, hit=h, energy=e, dice=d, dist=centroid_dist(m, wt),
                                 sal_auc=saliency_auc(m, wt, brain), ms_per_slice=ms))
            if i % 25 == 0:
                print(f"{run} {i}/{len(ds)}", flush=True)
        df = pd.DataFrame(rows).merge(small[["patient_id", "slice_z", "lesion_area"]], left_on="row", right_index=True)
        df.to_csv(C.RESULTS_DIR / f"occlusion_ablation_{run}.csv", index=False)
        for sname, sel in {"<200px": df.lesion_area < MAX_AREA, "<50px": df.lesion_area < C.TINY_MAX}.items():
            for cfg, g in df[sel].groupby("config", sort=False):
                out_all.append(dict(run=run, subset=sname, config=cfg, n_slices=len(g), hit=g.hit.mean(),
                                    dice=g.dice.mean(), energy=g.energy.mean(), sal_auc=g.sal_auc.mean(),
                                    dist=g.dist.mean(), ms_per_slice=g.ms_per_slice.mean()))
        del model; torch.cuda.empty_cache()
    s = pd.DataFrame(out_all)
    s.to_csv(C.RESULTS_DIR / "occlusion_ablation_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
