"""Phase 1.2 + 3.1 - weak localisation against WT / TC / ET masks, no retraining.

For every TEST slice with label 1 and every CAM configuration:
  * Pointing-game hit   : heat-map peak inside the region mask
  * Energy-in-mask      : sum(cam * mask) / sum(cam)
  * Thresholded CAM Dice: cam scaled to [0, 1], pred = cam >= 0.5, Dice with the region mask
Region masks (MSD labels): WT = {1,2,3}, TC = {2,3}, ET = {3}.
For TC and ET only the slices that actually contain that region are counted.

Summaries are given per slice AND per patient (mean of each test patient's slice
mean), so patients with many tumour slices do not dominate the average.

CAM configurations
  L4      : last stage, 7x7 (ResNet layer4 / DenseNet denseblock4 + norm5 / ConvNeXt last stage)
  DB3     : DenseNet denseblock3, 14x14              (DenseNet only)
  DB3+L4  : Layer-CAM fused over denseblock3 and the last stage (DenseNet only)

Run:  python src/xai_regions.py densenet121 resnet18
      set BL_VARIANT=crop & python src/xai_regions.py densenet121
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as C
from data import SliceDataset, load_meta
from evaluate import load_ckpt

METHODS = {"Grad-CAM": GradCAM, "Grad-CAM++": GradCAMPlusPlus, "Layer-CAM": LayerCAM}


def configs(model, name):
    """(config label, CAM class, target layers) to evaluate for one backbone."""
    last = {"resnet18": lambda: [model.layer4[-1]],
            "densenet121": lambda: [model.features.norm5],
            "convnext_tiny": lambda: [model.stages[-1]]}[name]()
    out = [(f"{m}@L4", cls, last) for m, cls in METHODS.items()]
    if name == "densenet121":
        db3 = [model.features.denseblock3]
        out += [(f"{m}@DB3", cls, db3) for m, cls in METHODS.items()]
        out += [("Layer-CAM@DB3+L4", LayerCAM, db3 + last)]
    if name == "convnext_tiny":
        # timm stages[2] = 14x14 (torchvision features[5]), stages[1] = 28x28 (features[3])
        out += [("Layer-CAM@S2", LayerCAM, [model.stages[2]]), ("Layer-CAM@S1", LayerCAM, [model.stages[1]])]
    return out


def centroid_dist(cam, mask):
    """Distance in pixels (224 grid) between the centroid of the hot region (cam >= 0.5,
    weighted by cam) and the centroid of the mask."""
    w = cam * (cam >= 0.5)
    yy, xx = np.indices(cam.shape)
    cy, cx = (w * yy).sum() / (w.sum() + 1e-8), (w * xx).sum() / (w.sum() + 1e-8)
    my, mx = np.argwhere(mask > 0).mean(0)
    return float(np.hypot(cy - my, cx - mx))


def region_masks(seg):
    """seg (224, 224) multi-class -> dict of binary masks."""
    return {r: np.isin(seg, labels).astype(np.uint8) for r, labels in C.REGIONS.items()}


def score(cam, mask):
    """cam already masked to the brain and scaled to [0, 1]."""
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    hit = int(mask[peak] > 0)
    energy = float((cam * mask).sum() / (cam.sum() + 1e-8))
    pred = cam >= 0.5
    dice = float(2 * (pred & (mask > 0)).sum() / (pred.sum() + mask.sum() + 1e-8))
    return hit, energy, dice


def run_model(run):
    model, ck = load_ckpt(run)
    model.float()
    meta = load_meta("test")
    pos = meta[meta.label == 1].reset_index(drop=True)
    ds = SliceDataset(pos, channels=ck["channels"], with_seg=True)
    dl = DataLoader(ds, batch_size=8, num_workers=4, shuffle=False)

    rows = []
    for cfg, cls, layers in configs(model, ck["model"]):
        cam_fn = cls(model=model, target_layers=layers)
        t0 = time.time()
        for x, _, seg, idx in tqdm(dl, desc=f"{run} {cfg}"):
            x = x.cuda()
            maps = cam_fn(input_tensor=x, targets=[BinaryClassifierOutputTarget(1)] * len(x))
            xm, sg = x.cpu().numpy(), seg.numpy()
            for b in range(len(x)):
                brain = (np.abs(xm[b]).sum(0) > 0)
                cam = maps[b] * brain                      # ignore activation outside the head
                cam = cam / (cam.max() + 1e-8)             # [0, 1] for the Dice threshold
                for reg, mask in region_masks(sg[b]).items():
                    present = bool(mask.any())
                    h, e, d = score(cam, mask) if present else (np.nan, np.nan, np.nan)
                    rows.append(dict(row=int(idx[b]), config=cfg, region=reg, present=present,
                                     hit=h, energy=e, dice=d,
                                     dist=centroid_dist(cam, mask) if present else np.nan))
        cam_fn.activations_and_grads.release()
        print(f"{cfg}: {(time.time() - t0) / len(pos) * 1000:.1f} ms / slice", flush=True)
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows).merge(pos[["patient_id", "slice_z", "lesion_area", "tc_area", "et_area"]],
                                  left_on="row", right_index=True)
    df.to_csv(C.RESULTS_DIR / f"xai_regions_{run}.csv", index=False)
    return df


def summarise(df, run):
    """Slice-level and patient-level means per config x region x lesion-size subset."""
    subsets = {"all": df.lesion_area > 0, "<200px": df.lesion_area < 200, "<50px": df.lesion_area < C.TINY_MAX}
    out = []
    for sname, sel in subsets.items():
        d = df[sel & df.present]
        for (cfg, reg), g in d.groupby(["config", "region"], sort=False):
            pp = g.groupby("patient_id").hit.mean()
            out.append(dict(run=run, subset=sname, config=cfg, region=reg, n_slices=len(g),
                            n_patients=len(pp), hit=g.hit.mean(), hit_per_patient=pp.mean(),
                            energy=g.energy.mean(), dice=g.dice.mean(),
                            dist=g.dist.mean() if "dist" in g else np.nan))
    s = pd.DataFrame(out)
    s.to_csv(C.RESULTS_DIR / f"xai_regions_summary_{run}.csv", index=False)
    return s


def main():
    runs = sys.argv[1:] or ["densenet121", "resnet18"]
    for run in runs:
        s = summarise(run_model(run), run)
        print(s[s.subset == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
