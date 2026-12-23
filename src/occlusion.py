"""Phase 3.2 - occlusion sensitivity on small lesions, gradient-free.

A grey patch (value 0 = brain mean after z-scoring) slides over the image; the drop
of the "lesion" logit when a region is hidden tells how much the model relies on it.
Two patch sizes are compared on every TEST positive slice with lesion < 200 px:
    16x16, stride 8   (27 x 27 = 729 forward passes per slice)
    32x32, stride 16  (13 x 13 = 169 forward passes per slice)
Scored exactly like the CAMs (xai_regions.py): pointing hit, energy-in-mask, CAM Dice,
against WT / TC / ET, plus the inference time per slice.

Run:  python src/occlusion.py densenet121
"""
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import Occlusion
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

import config as C
from data import SliceDataset, load_meta
from evaluate import load_ckpt
from xai_regions import region_masks, score

PATCHES = {"Occlusion 32/16": (32, 16), "Occlusion 16/8": (16, 8)}
MAX_AREA = 200


def to_map(attr, brain):
    """captum attribution (3, H, W) -> non-negative brain-masked map scaled to [0, 1]."""
    a = np.clip(attr.sum(0), 0, None) * brain
    return a / (a.max() + 1e-8)


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "densenet121"
    model, ck = load_ckpt(run)
    model.float()

    def forward(x):  # mixed precision only for speed; attribution maths stays in fp32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x).float()

    occ = Occlusion(forward)
    meta = load_meta("test")
    small = meta[(meta.label == 1) & (meta.lesion_area < MAX_AREA)].reset_index(drop=True)
    ds = SliceDataset(small, channels=ck["channels"], with_seg=True)
    print(f"{len(small)} test slices with a lesion < {MAX_AREA} px, {small.patient_id.nunique()} patients")

    rows, maps_keep = [], {}
    for i in range(len(ds)):
        x, _, seg, _ = ds[i]
        x = x[None].cuda()
        brain = (x[0].abs().sum(0) > 0).cpu().numpy()
        masks = region_masks(seg.numpy())
        for name, (p, s) in PATCHES.items():
            torch.cuda.synchronize(); t0 = time.time()
            attr = occ.attribute(x, sliding_window_shapes=(3, p, p), strides=(3, s, s),
                                 baselines=0.0, target=0, perturbations_per_eval=256)
            torch.cuda.synchronize(); ms = (time.time() - t0) * 1000
            m = to_map(attr[0].detach().cpu().numpy(), brain)
            maps_keep[(i, name)] = m.astype(np.float16)
            for reg, mask in masks.items():
                present = bool(mask.any())
                h, e, d = score(m, mask) if present else (np.nan, np.nan, np.nan)
                rows.append(dict(row=i, config=name, region=reg, present=present, hit=h, energy=e,
                                 dice=d, ms_per_slice=ms))
        if i % 50 == 0:
            print(f"{i}/{len(ds)}", flush=True)

    df = pd.DataFrame(rows).merge(small[["patient_id", "slice_z", "lesion_area"]], left_on="row", right_index=True)
    df.to_csv(C.RESULTS_DIR / f"occlusion_{run}.csv", index=False)

    out = []
    for sname, sel in {"<200px": df.lesion_area < MAX_AREA, "<50px": df.lesion_area < C.TINY_MAX}.items():
        d = df[sel & df.present]
        for (cfg, reg), g in d.groupby(["config", "region"], sort=False):
            pp = g.groupby("patient_id").hit.mean()
            out.append(dict(run=run, subset=sname, config=cfg, region=reg, n_slices=len(g),
                            n_patients=len(pp), hit=g.hit.mean(), hit_per_patient=pp.mean(),
                            energy=g.energy.mean(), dice=g.dice.mean(), ms_per_slice=g.ms_per_slice.mean()))
    summ = pd.DataFrame(out)
    summ.to_csv(C.RESULTS_DIR / f"occlusion_summary_{run}.csv", index=False)
    print(summ.round(4).to_string(index=False))
    figure(model, ds, df, maps_keep, run)


def figure(model, ds, df, maps_keep, run):
    """Two small lesions: FLAIR + WT contour | Grad-CAM 7x7 | Grad-CAM 14x14 | occlusion 32 | occlusion 16."""
    wt = df[df.region == "WT"].pivot_table(index="row", columns="config", values="hit")
    pick = wt[(wt["Occlusion 16/8"] == 1)].index.tolist()
    lesion = df.drop_duplicates("row").set_index("row").lesion_area
    pick = sorted(pick, key=lambda r: lesion[r])[:: max(1, len(pick) // 2)][:2] or list(wt.index[:2])
    cams = {"Grad-CAM 7x7": GradCAM(model=model, target_layers=[model.features.norm5]),
            "Grad-CAM 14x14": GradCAM(model=model, target_layers=[model.features.denseblock3])}
    fig, axes = plt.subplots(len(pick), 5, figsize=(16, 3.5 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(pick):
        x, _, seg, _ = ds[i]
        flair = x[0].numpy(); brain = np.abs(x.numpy()).sum(0) > 0
        flair = (flair - flair.min()) / (np.ptp(flair) + 1e-8)
        cnts, _ = cv2.findContours((seg.numpy() > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        panels = [("FLAIR", None)]
        for n, c in cams.items():
            m = c(input_tensor=x[None].cuda(), targets=[BinaryClassifierOutputTarget(1)])[0] * brain
            panels.append((n, m / (m.max() + 1e-8)))
        panels += [(n, maps_keep[(i, n)].astype(np.float32)) for n in PATCHES]
        rec = ds.meta.iloc[i]
        for c, (name, m) in enumerate(panels):
            ax = axes[r, c]; ax.imshow(flair, cmap="gray")
            if m is not None:
                ax.imshow(m, cmap="jet", alpha=0.45)
                py, px = np.unravel_index(np.argmax(m), m.shape)
                hit = seg.numpy()[py, px] > 0
                ax.plot(px, py, marker="x", color="lime" if hit else "red", ms=12, mew=3)
                name = f"{name}  {'HIT' if hit else 'MISS'}"
            else:
                name = f"{rec.patient_id} z={rec.slice_z}  {rec.lesion_area} px"
            for cn in cnts:
                ax.plot(cn[:, 0, 0], cn[:, 0, 1], color="white", lw=1.4)
            ax.set_title(name, fontsize=10); ax.axis("off")
    fig.suptitle(f"{run}: white = whole tumour, green x = hit, red x = miss", fontsize=11)
    fig.tight_layout()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"small_lesion_maps_{run}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
