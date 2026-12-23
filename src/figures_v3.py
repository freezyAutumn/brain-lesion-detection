"""Phase 6.5 - four figures, each saved as 300 dpi PNG and vector PDF in results/figures/.

  fig1_subregion_bars   WT -> TC -> ET, 3 CNNs side by side, Grad-CAM 7x7, 95% patient-bootstrap CI
  fig2_occlusion        >500 px / ~150 px / <50 px slices: image + contour, square (0), circle (0),
                        circle stride 4 (mean), 2x zoom of the last one
  fig3_architectures    same slices: DenseNet-121 Layer-CAM 14x14, ConvNeXt-Tiny Layer-CAM 14x14,
                        ConvNeXt-Tiny circle occlusion, ViT-Tiny attention rollout
  fig4_size_curve       sensitivity / hit / Dice vs log(lesion area), 50 px line

Run after stats.py, xai_regions.py, occlusion_ablation.py and vit_rollout.py:
      python src/figures_v3.py
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

import config as C
import occlusion_ablation as O
from data import SliceDataset, load_meta
from evaluate import load_ckpt
from vit_rollout import Rollout

R = C.PROJECT_DIR / "results"
FIG = R / "figures"
MODELS = [("ResNet-18", "resnet18"), ("DenseNet-121", "densenet121"), ("ConvNeXt-Tiny", "convnext_tiny")]
COLORS = {"ResNet-18": "#4C72B0", "DenseNet-121": "#DD8452", "ConvNeXt-Tiny": "#55A868", "ViT-Tiny": "#8172B3",
          "DenseNet-121 Layer-CAM 14x14": "#C44E52"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


# ---------------------------------------------------------------- figure 1
def fig1():
    ci = pd.read_csv(R / "stats" / "localisation_ci.csv")
    ci = ci[(ci.subset == "all") & (ci.config == "Grad-CAM@L4")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    regs, w = ["WT", "TC", "ET"], 0.26
    for ax, m, lab in ((axes[0], "hit", "Pointing hit"), (axes[1], "dice", "Dice (map ≥ 0.5)")):
        for k, (name, _) in enumerate(MODELS):
            d = ci[ci.model == name].set_index("region").reindex(regs)
            x = np.arange(3) + (k - 1) * w
            ax.bar(x, d[m], w, color=COLORS[name], label=name)
            ax.errorbar(x, d[m], yerr=[d[m] - d[f"{m}_lo"], d[f"{m}_hi"] - d[m]], fmt="none", ecolor="black",
                        capsize=3, lw=1)
        ax.set_xticks(range(3), ["Whole tumour", "Tumour core", "Enhancing"])
        ax.set_ylabel(lab); ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Grad-CAM 7x7 localisation by tumour sub-region, BraTS test set (95% CI, patient bootstrap)",
                 fontsize=12)
    fig.tight_layout()
    save(fig, "fig1_subregion_bars")


# ---------------------------------------------------------------- shared drawing helpers
def gray(x):
    f = x[0].copy()
    return (f - f.min()) / (np.ptp(f) + 1e-8)


def draw(ax, img, m, seg, title, box=None):
    """img in [0,1]; m in [0,1] or None; box = (y0, x0, size) to zoom."""
    cnts, _ = cv2.findContours((seg > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ax.imshow(img, cmap="gray")
    if m is not None:
        ax.imshow(m, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        py, px = np.unravel_index(np.argmax(m), m.shape)
        hit = seg[py, px] > 0
        ax.plot(px, py, marker="x", color="lime" if hit else "red", ms=11, mew=2.5)
        title = f"{title}\n{'HIT' if hit else 'MISS'}"
    for c in cnts:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color="white", lw=1.2)
    if box is not None:
        y0, x0, s = box
        ax.set_xlim(x0, x0 + s); ax.set_ylim(y0 + s, y0)
    ax.set_title(title, fontsize=10); ax.axis("off")


def zoom_box(seg, size=112):
    cy, cx = np.argwhere(seg > 0).mean(0)
    y0 = int(np.clip(cy - size / 2, 0, C.IMG_SIZE - size)); x0 = int(np.clip(cx - size / 2, 0, C.IMG_SIZE - size))
    return y0, x0, size


def pick_slices():
    """Three test slices with a whole-tumour lesion of about 800, 150 and 30 px."""
    meta = load_meta("test")
    pos = meta[meta.label == 1].reset_index(drop=True)
    out = []
    for target, lo, hi in ((800, 500, 1e9), (150, 100, 200), (30, 1, 50)):
        c = pos[(pos.lesion_area >= lo) & (pos.lesion_area < hi)]
        c = c[~c.patient_id.isin([o.patient_id for o in out])]
        out.append(c.iloc[(c.lesion_area - target).abs().argsort().iloc[0]])
    return pd.DataFrame(out).reset_index(drop=True)


def pick_fig2():
    """Occlusion figure rows, all from the < 200 px subset the ablation table covers:
    two slices of about 150 and 80 px where the square patch misses and the circle hits
    (DenseNet-121), plus the < 50 px slice closest to 30 px, which every setting misses."""
    d = pd.read_csv(R / "occlusion_ablation_densenet121.csv", dtype={"patient_id": str})
    p = d.pivot_table(index=["patient_id", "slice_z", "lesion_area"], columns="config", values="hit").reset_index()
    gain = p[(p["Square 16, s8, fill 0"] == 0) & (p["Circle r8, s8, fill 0"] == 1) & (p["Circle r8, s4, fill mean"] == 1)]
    allmiss = p[(p.lesion_area < 50) & (p.drop(columns=["patient_id", "slice_z", "lesion_area"]).sum(axis=1) == 0)]
    rows = []
    for src, target in ((gain, 150), (gain, 80), (allmiss, 30)):
        src = src[~src.patient_id.isin([r.patient_id for r in rows])]
        rows.append(src.iloc[(src.lesion_area - target).abs().argsort().iloc[0]])
    meta = load_meta("test")
    key = pd.DataFrame(rows)[["patient_id", "slice_z"]]
    return key.merge(meta, on=["patient_id", "slice_z"]).reset_index(drop=True)


def occ_maps(model, x, brain_t, brain):
    out = {}
    for name, (sh, st, fk) in O.SETTINGS.items():
        out[name] = O.normalise(O.occlusion_map(model, x, O.patch_masks(sh, st), O.fill_value(x, brain_t, fk)), brain)
    return out


# ---------------------------------------------------------------- figure 2
def fig2(cases):
    model, _ = load_ckpt("densenet121"); model.float()
    ds = SliceDataset(cases, with_seg=True)
    fig, axes = plt.subplots(len(cases), 5, figsize=(16, 3.4 * len(cases)))
    for r in range(len(cases)):
        x, _, seg, _ = ds[r]
        seg = (seg.numpy() > 0).astype(np.uint8); xc = x.cuda()
        brain_t = xc.abs().sum(0) > 0; brain = brain_t.cpu().numpy()
        om = occ_maps(model, xc, brain_t, brain)
        img = gray(x.numpy()); rec = cases.iloc[r]
        draw(axes[r, 0], img, None, seg, f"{rec.patient_id} z={rec.slice_z}\nlesion {int(rec.lesion_area)} px")
        draw(axes[r, 1], img, om["Square 16, s8, fill 0"], seg, "Square 16, stride 8, fill 0")
        draw(axes[r, 2], img, om["Circle r8, s8, fill 0"], seg, "Circle r=8, stride 8, fill 0")
        draw(axes[r, 3], img, om["Circle r8, s4, fill mean"], seg, "Circle r=8, stride 4, fill mean")
        draw(axes[r, 4], img, om["Circle r8, s4, fill mean"], seg, "2x zoom of the previous map", zoom_box(seg))
    fig.suptitle("Occlusion settings, DenseNet-121 (white = whole tumour, green x = peak inside, red x = outside)\n"
                 "Rows 1-2: square misses, circle hits; row 3: a lesion under 50 px", fontsize=12)
    fig.tight_layout()
    save(fig, "fig2_occlusion")


# ---------------------------------------------------------------- figure 3
def layercam(model, layer, x, brain):
    cam = LayerCAM(model=model, target_layers=[layer])
    m = cam(input_tensor=x[None], targets=[BinaryClassifierOutputTarget(1)])[0] * brain
    cam.activations_and_grads.release()
    return m / (m.max() + 1e-8)


def fig3(cases):
    dn, _ = load_ckpt("densenet121"); dn.float()
    cx, _ = load_ckpt("convnext_tiny"); cx.float()
    vit, _ = load_ckpt("vit_tiny"); vit.float(); roll = Rollout(vit)
    ds = SliceDataset(cases, with_seg=True)
    fig, axes = plt.subplots(len(cases), 5, figsize=(16, 3.4 * len(cases)))
    for r in range(len(cases)):
        x, _, seg, _ = ds[r]
        seg = (seg.numpy() > 0).astype(np.uint8); xc = x.cuda()
        brain_t = xc.abs().sum(0) > 0; brain = brain_t.cpu().numpy()
        img = gray(x.numpy()); rec = cases.iloc[r]
        occ = O.normalise(O.occlusion_map(cx, xc, O.patch_masks("circle", 4), O.fill_value(xc, brain_t, "mean")), brain)
        rv = roll(xc[None])[0] * brain
        panels = [("DenseNet-121\nLayer-CAM 14x14", layercam(dn, dn.features.denseblock3, xc, brain)),
                  ("ConvNeXt-Tiny\nLayer-CAM 14x14", layercam(cx, cx.stages[2], xc, brain)),
                  ("ConvNeXt-Tiny\ncircle occlusion", occ),
                  ("ViT-Tiny\nattention rollout", rv / (rv.max() + 1e-8))]
        draw(axes[r, 0], img, None, seg, f"{rec.patient_id} z={rec.slice_z}\nlesion {int(rec.lesion_area)} px")
        for c, (t, m) in enumerate(panels, 1):
            draw(axes[r, c], img, m, seg, t.replace("\n", " "))
    fig.suptitle("Same slices, four explanation methods (white = whole tumour)", fontsize=12)
    fig.tight_layout()
    save(fig, "fig3_architectures")


# ---------------------------------------------------------------- figure 4
EDGES = np.array([1, 20, 35, 50, 75, 100, 150, 200, 350, 500, 1000, 2000, 5000])


def binned(area, val):
    idx = np.digitize(area, EDGES) - 1
    xs, ys = [], []
    for b in range(len(EDGES) - 1):
        s = idx == b
        if s.sum() >= 5:
            xs.append(np.sqrt(EDGES[b] * EDGES[b + 1])); ys.append(val[s].mean())
    return xs, ys


def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    for name, run in MODELS + [("ViT-Tiny", "vit_tiny")]:
        f = R / f"test_pred_{run}.csv"
        if f.exists():
            p = pd.read_csv(f); p = p[p.label == 1]
            axes[0].plot(*binned(p.lesion_area.values, p.pred.values), "o-", color=COLORS[name], label=name)
    curves = [(n, r, "Grad-CAM@L4", f"{n} Grad-CAM 7x7") for n, r in MODELS] + \
             [("DenseNet-121 Layer-CAM 14x14", "densenet121", "Layer-CAM@DB3", "DenseNet-121 Layer-CAM 14x14"),
              ("ViT-Tiny", "vit_tiny", "Rollout@14x14", "ViT-Tiny rollout")]
    for col, run, cfg, lab in curves:
        f = R / f"xai_regions_{run}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[(d.config == cfg) & (d.region == "WT") & d.present.astype(bool)]
        for ax, m in ((axes[1], "hit"), (axes[2], "dice")):
            ax.plot(*binned(d.lesion_area.values, d[m].values), "o-", color=COLORS[col], label=lab,
                    ls="--" if "Layer" in lab or "rollout" in lab else "-")
    for ax, t in zip(axes, ("Detection sensitivity", "Pointing hit, whole tumour", "Dice, whole tumour")):
        ax.set_xscale("log"); ax.set_xlim(10, 5000); ax.set_ylim(0, 1.02)
        ax.axvline(50, color="gray", ls=":", lw=1.5); ax.text(52, 0.95, "50 px", color="gray")
        ax.set_xlabel("Lesion area on the slice (px, log scale)"); ax.set_title(t)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_size_curve")


def main():
    torch.backends.cudnn.benchmark = True
    fig1()
    fig4()
    cases = pick_slices()
    cases.to_csv(R / "figures" / "fig23_cases.csv", index=False)
    fig2(pick_fig2())
    fig3(cases)


if __name__ == "__main__":
    main()
