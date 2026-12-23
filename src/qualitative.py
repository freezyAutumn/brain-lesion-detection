"""Phase 5.1 - qualitative zoom-in panels, BraTS and MS3SEG test cases.

One row per case:
  1. FLAIR + manual segmentation contours (BraTS: WT white, TC yellow, ET red; MS: lesion white)
     with the zoom window drawn as a dashed box
  2. DenseNet-121 Grad-CAM, last layer 7x7
  3. DenseNet-121 Layer-CAM, denseblock3 14x14
  4. Tight-crop DenseNet-121 Grad-CAM 7x7, on the cropped slice
  5. 2x / 3x zoom on the lesion: Layer-CAM 14x14, o = Grad-CAM 7x7 peak, x = Layer-CAM peak

Each heat-map title reports hit / miss of the peak, the area of the hot region (cam >= 0.5)
relative to the manual mask, and how many separate lesion components the hot region touches,
which is what the figure captions discuss (boundary over-extension, missed satellite lesions).

Run (after the BraTS and MS models are trained):  python src/qualitative.py
"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from pytorch_grad_cam import GradCAM, LayerCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from scipy import ndimage

import config as C
from train import build_model

P = C.PROJECT_DIR
DATASETS = {
    "brats": dict(base=(P / "data" / "slices", P / "data" / "metadata.csv", P / "checkpoints" / "densenet121.pt"),
                  crop=(P / "data" / "slices_crop", P / "data" / "metadata_crop.csv", P / "checkpoints" / "crop" / "densenet121.pt"),
                  xai=P / "results" / "xai_regions_densenet121.csv"),
    "ms3seg": dict(base=(P / "data" / "ms3seg" / "slices", P / "data" / "ms3seg" / "metadata.csv", P / "checkpoints" / "ms" / "densenet121.pt"),
                   crop=(P / "data" / "ms3seg" / "slices_crop", P / "data" / "ms3seg" / "metadata_crop.csv", P / "checkpoints" / "ms_crop" / "densenet121.pt"),
                   xai=P / "results" / "ms" / "xai_regions_densenet121.csv"),
}


def load_model(path):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    m = build_model(ck["model"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.cuda().eval().float()


class Slices:
    """Random access to one stored slice by (patient, z) - base and crop have different array indices."""

    def __init__(self, slice_dir, meta_file):
        self.dir = slice_dir
        self.meta = pd.read_csv(meta_file, dtype={"patient_id": str}).set_index(["patient_id", "slice_z"])

    def get(self, pid, z):
        k = int(self.meta.loc[(pid, z), "array_idx"])
        img = np.asarray(np.load(self.dir / f"{pid}_img.npy", mmap_mode="r")[k], dtype=np.float32)
        seg = np.asarray(np.load(self.dir / f"{pid}_seg.npy", mmap_mode="r")[k])
        return img, seg


def cams(model, img):
    """Grad-CAM 7x7 and Layer-CAM 14x14, brain-masked and scaled to [0, 1]."""
    x = torch.from_numpy(img)[None].cuda()
    brain = np.abs(img).sum(0) > 0
    out = {}
    for name, cls, layer in (("gc7", GradCAM, model.features.norm5), ("lc14", LayerCAM, model.features.denseblock3)):
        with cls(model=model, target_layers=[layer]) as c:
            m = c(input_tensor=x, targets=[BinaryClassifierOutputTarget(1)])[0] * brain
        out[name] = m / (m.max() + 1e-8)
    with torch.no_grad():
        out["prob"] = float(torch.sigmoid(model(x)).item())
    return out


def lesion_mask(seg, dataset):
    return (seg > 0) if dataset == "brats" else (seg == 1)


def stats(cam, mask):
    """hit of the peak, hot-area / mask-area, lesion components touched by the hot region."""
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    hot = cam >= 0.5
    lab, n = ndimage.label(mask)
    touched = len(set(np.unique(lab[hot])) - {0})
    return dict(hit=bool(mask[peak]), peak=peak, ratio=float(hot.sum() / max(mask.sum(), 1)), touched=touched, n_comp=n)


def pick_cases(dataset, xai, base):
    """Indices (patient, z, label) of the cases shown in the figure."""
    pos = xai[(xai.region == ("WT" if dataset == "brats" else "Lesion")) & xai.present]
    gc = pos[pos.config == "Grad-CAM@L4"].set_index(["patient_id", "slice_z"])
    lc = pos[pos.config == "Layer-CAM@DB3"].set_index(["patient_id", "slice_z"])
    both = gc[["lesion_area", "hit", "energy"]].join(lc[["hit"]], rsuffix="_lc")
    cases = []
    if dataset == "brats":
        big = both[(both.lesion_area > 3000) & (both.hit == 1)].sort_values("energy", ascending=False)
        cases.append((*big.index[0], "Large tumour"))
        # tumour crossing the midline: mask on both halves of the brain bounding box
        best, best_area = None, 0
        used = {cases[0][0]}
        for (pid, z), r in both[both.lesion_area > 1500].iterrows():
            if pid in used:          # a different patient from the large-tumour case
                continue
            img, seg = base.get(pid, z)
            xs = np.nonzero(np.abs(img).sum(0).any(0))[0]
            mid = (xs.min() + xs.max()) // 2
            m = seg > 0
            left, right = m[:, :mid].sum(), m[:, mid:].sum()
            if min(left, right) / m.sum() > 0.25 and r.lesion_area > best_area:
                best, best_area = (pid, z), r.lesion_area
        cases.append((*best, "Tumour across the midline"))
        tiny = both[(both.lesion_area < C.TINY_MAX)].sort_values(["hit_lc", "lesion_area"], ascending=[False, False])
        cases.append((*tiny.index[0], "Lesion < 50 px"))
    else:
        # several separate lesions on one slice, a tiny one, and a mid-size one
        ncomp = {}
        for (pid, z) in both.index:
            _, seg = base.get(pid, z)
            ncomp[(pid, z)] = ndimage.label(seg == 1)[1]
        both["n_comp"] = pd.Series(ncomp)
        # several separate lesions, a case where Layer-CAM 14x14 hits, a mid-size and a tiny lesion,
        # each from a different patient
        used = set()

        def first(df, label):
            for (pid, z) in df.index:
                if pid not in used:
                    used.add(pid); cases.append((pid, z, label)); return

        multi = both[both.n_comp >= 4].sort_values("lesion_area", ascending=False)
        first(multi, f"{int(multi.n_comp.iloc[0])} separate lesions")
        first(both[both.hit_lc == 1].sort_values("lesion_area"), "Layer-CAM 14x14 hit")
        first(both[(both.lesion_area >= 200) & (both.lesion_area <= 600) & (both.n_comp <= 2)]
              .sort_values("lesion_area"), "Mid-size lesion")
        first(both[both.lesion_area < C.TINY_MAX].sort_values("lesion_area", ascending=False), "Lesion < 50 px")
    return cases


def zoom_window(mask):
    """Square window around the smallest lesion component; 3x zoom, 2x if the lesion is too big."""
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    comp = lab == (1 + int(np.argmin(sizes)))
    ys, xs = np.nonzero(comp)
    side = 75 if max(np.ptp(ys), np.ptp(xs)) < 55 else 112
    cy, cx = int(ys.mean()), int(xs.mean())
    y0 = int(np.clip(cy - side // 2, 0, 224 - side)); x0 = int(np.clip(cx - side // 2, 0, 224 - side))
    return y0, x0, side


def contours(ax, seg, dataset, offset=(0, 0), lw=1.3):
    oy, ox = offset
    layers = ([("WT", (1, 2, 3), "white"), ("TC", (2, 3), "yellow"), ("ET", (3,), "red")]
              if dataset == "brats" else [("Lesion", (1,), "white")])
    for _, labels, col in layers:
        cn, _ = cv2.findContours(np.isin(seg, labels).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cn:
            ax.plot(c[:, 0, 0] - ox, c[:, 0, 1] - oy, color=col, lw=lw)


def figure(dataset):
    cfg = DATASETS[dataset]
    base, crop = Slices(*cfg["base"][:2]), Slices(*cfg["crop"][:2])
    m_base, m_crop = load_model(cfg["base"][2]), load_model(cfg["crop"][2])
    xai = pd.read_csv(cfg["xai"], dtype={"patient_id": str})
    cases = pick_cases(dataset, xai, base)

    fig, axes = plt.subplots(len(cases), 5, figsize=(17, 3.6 * len(cases)))
    axes = np.atleast_2d(axes)
    log = []
    for r, (pid, z, label) in enumerate(cases):
        img, seg = base.get(pid, z)
        cimg, cseg = crop.get(pid, z)
        mask, cmask = lesion_mask(seg, dataset), lesion_mask(cseg, dataset)
        cb, cc = cams(m_base, img), cams(m_crop, cimg)
        s_gc, s_lc, s_cr = stats(cb["gc7"], mask), stats(cb["lc14"], mask), stats(cc["gc7"], cmask)
        flair = (img[0] - img[0].min()) / (np.ptp(img[0]) + 1e-8)
        cflair = (cimg[0] - cimg[0].min()) / (np.ptp(cimg[0]) + 1e-8)
        y0, x0, side = zoom_window(mask)
        area = int(base.meta.loc[(pid, z), "lesion_area"])

        ax = axes[r, 0]; ax.imshow(flair, cmap="gray"); contours(ax, seg, dataset)
        ax.add_patch(Rectangle((x0, y0), side, side, fill=False, ls="--", ec="cyan", lw=1.2))
        ax.set_title(f"{label}\n{pid} z={z}, {area} px, p={cb['prob']:.2f}", fontsize=9)

        def heat(ax, bg, cam, sg, st, name):
            ax.imshow(bg, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.45); contours(ax, sg, dataset, lw=1.0)
            ax.plot(st["peak"][1], st["peak"][0], "x", color="lime" if st["hit"] else "red", ms=11, mew=3)
            ax.set_title(f"{name}  {'HIT' if st['hit'] else 'MISS'}\nhot area {st['ratio']:.1f}x mask, "
                         f"{st['touched']}/{st['n_comp']} lesions", fontsize=9)

        heat(axes[r, 1], flair, cb["gc7"], seg, s_gc, "Grad-CAM 7x7")
        heat(axes[r, 2], flair, cb["lc14"], seg, s_lc, "Layer-CAM 14x14")
        heat(axes[r, 3], cflair, cc["gc7"], cseg, s_cr, "Tight crop Grad-CAM")

        ax = axes[r, 4]; win = (slice(y0, y0 + side), slice(x0, x0 + side))
        ax.imshow(flair[win], cmap="gray", extent=(-0.5, side - 0.5, side - 0.5, -0.5))
        ax.imshow(cb["lc14"][win], cmap="jet", alpha=0.45, extent=(-0.5, side - 0.5, side - 0.5, -0.5))
        contours(ax, seg[win], dataset, lw=1.6)
        for st, mk in ((s_gc, "o"), (s_lc, "x")):
            py, px = st["peak"]
            if y0 <= py < y0 + side and x0 <= px < x0 + side:
                ax.plot(px - x0, py - y0, mk, color="lime" if st["hit"] else "red", ms=12, mew=3, mfc="none")
        ax.set_xlim(-0.5, side - 0.5); ax.set_ylim(side - 0.5, -0.5)
        ax.set_title(f"{224 // side}x zoom, Layer-CAM 14x14\no Grad-CAM peak, x Layer-CAM peak", fontsize=9)
        for a in axes[r]:
            a.axis("off")
        log.append(dict(dataset=dataset, case=label, patient_id=pid, slice_z=int(z), area=area, prob=cb["prob"],
                        **{f"{k}_{n}": (v if not isinstance(v, tuple) else list(map(int, v)))
                           for n, s in (("gc7", s_gc), ("lc14", s_lc), ("crop", s_cr)) for k, v in s.items()}))
    legend = ("white WT, yellow TC, red ET" if dataset == "brats" else "white = manual MS lesion segmentation")
    fig.suptitle(f"{'BraTS' if dataset == 'brats' else 'MS3SEG'} test cases, DenseNet-121: {legend}; "
                 "green = peak inside the mask, red = outside", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))   # leave room for the suptitle
    out = P / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"qualitative_{dataset}.png", dpi=120)
    plt.close(fig)
    return log


def compact_figure(log):
    """4 cases on one figure for the main presentation: manual segmentation | Grad-CAM 7x7 |
    Layer-CAM 14x14 | zoom. Cases are taken from the full figures (same patients and slices)."""
    want = [("brats", lambda c: c == "Large tumour"), ("brats", lambda c: c.startswith("Lesion < 50")),
            ("ms3seg", lambda c: "separate" in c), ("ms3seg", lambda c: c.startswith("Layer-CAM"))]
    picks = [next(c for c in log if c["dataset"] == d and f(c["case"])) for d, f in want]
    ctx = {}
    for d in ("brats", "ms3seg"):
        cfg = DATASETS[d]
        ctx[d] = (Slices(*cfg["base"][:2]), load_model(cfg["base"][2]))
    fig, axes = plt.subplots(len(picks), 4, figsize=(13.5, 3.5 * len(picks)))
    for r, c in enumerate(picks):
        d = c["dataset"]; base, model = ctx[d]
        img, seg = base.get(c["patient_id"], c["slice_z"])
        mask = lesion_mask(seg, d)
        cb = cams(model, img)
        s_gc, s_lc = stats(cb["gc7"], mask), stats(cb["lc14"], mask)
        flair = (img[0] - img[0].min()) / (np.ptp(img[0]) + 1e-8)
        y0, x0, side = zoom_window(mask)
        name = "BraTS" if d == "brats" else "MS3SEG"
        ax = axes[r, 0]; ax.imshow(flair, cmap="gray"); contours(ax, seg, d)
        ax.add_patch(Rectangle((x0, y0), side, side, fill=False, ls="--", ec="cyan", lw=1.2))
        case = f"{c['n_comp_lc14']} small lesions" if c["case"].startswith("Layer-CAM") else c["case"]
        ax.set_title(f"{name}: {case}, {c['area']} px\nmanual segmentation", fontsize=10)
        for ax, cam, st, lab in ((axes[r, 1], cb["gc7"], s_gc, "Grad-CAM 7x7"),
                                 (axes[r, 2], cb["lc14"], s_lc, "Layer-CAM 14x14")):
            ax.imshow(flair, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.45); contours(ax, seg, d, lw=1.0)
            ax.plot(st["peak"][1], st["peak"][0], "x", color="lime" if st["hit"] else "red", ms=11, mew=3)
            ax.set_title(f"{lab}  {'HIT' if st['hit'] else 'MISS'}\nhot area {st['ratio']:.0f}x the lesion", fontsize=10)
        ax = axes[r, 3]; win = (slice(y0, y0 + side), slice(x0, x0 + side))
        ext = (-0.5, side - 0.5, side - 0.5, -0.5)
        ax.imshow(flair[win], cmap="gray", extent=ext); ax.imshow(cb["lc14"][win], cmap="jet", alpha=0.45, extent=ext)
        contours(ax, seg[win], d, lw=1.6)
        for st, mk in ((s_gc, "o"), (s_lc, "x")):
            py, px = st["peak"]
            if y0 <= py < y0 + side and x0 <= px < x0 + side:
                ax.plot(px - x0, py - y0, mk, color="lime" if st["hit"] else "red", ms=12, mew=3, mfc="none")
        ax.set_xlim(-0.5, side - 0.5); ax.set_ylim(side - 0.5, -0.5)
        ax.set_title(f"{224 // side}x zoom\no Grad-CAM peak, x Layer-CAM peak", fontsize=10)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle("DenseNet-121 heat-maps vs manual segmentation; green = peak inside the lesion, red = outside",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(P / "results" / "figures" / "qualitative_compact.png", dpi=120)
    plt.close(fig)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main():
    log = figure("brats") + figure("ms3seg")
    json.dump(log, open(P / "results" / "qualitative_cases.json", "w"), indent=2, default=_jsonable)
    compact_figure(log)
    for c in log:
        print(c["dataset"], c["case"], c["patient_id"], c["slice_z"], c["area"], "| gc7", c["hit_gc7"],
              f"{c['ratio_gc7']:.1f}x", f"{c['touched_gc7']}/{c['n_comp_gc7']}", "| lc14", c["hit_lc14"],
              f"{c['ratio_lc14']:.1f}x", f"{c['touched_lc14']}/{c['n_comp_lc14']}", "| crop", c["hit_crop"])


if __name__ == "__main__":
    main()
