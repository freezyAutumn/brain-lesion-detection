"""Step 4 - weakly-supervised localisation with saliency maps (no segmentation training).

On every TEST slice with label 1, compute Grad-CAM, Grad-CAM++ and Layer-CAM from the
trained classifier, then score them against the ground-truth mask:
  * Pointing-game hit rate : peak pixel of the heat-map falls inside the mask
  * Energy-in-mask         : sum(heat inside mask) / sum(heat over whole slice)
A "chance" reference (mask area / brain area) is reported next to energy-in-mask.

Run:  python src/xai.py resnet18 densenet121 convnext_tiny
"""
import json
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def target_layer(model, name):
    """Last convolutional stage of each backbone (where CAMs are usually taken)."""
    if name == "resnet18":
        return [model.layer4[-1]]
    if name == "densenet121":
        return [model.features.norm5]
    if name == "convnext_tiny":
        return [model.stages[-1]]
    raise ValueError(name)


def score(cam, mask, brain):
    """cam, mask, brain: (224, 224). Returns hit (0/1), energy ratio, chance energy."""
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    hit = int(mask[peak] > 0)
    energy = float((cam * mask).sum() / (cam.sum() + 1e-8))
    chance = float(mask.sum() / max(brain.sum(), 1))
    return hit, energy, chance


def run_model(run):
    model, ck = load_ckpt(run)
    model.float()
    meta = load_meta("test")
    pos_meta = meta[meta.label == 1].reset_index(drop=True)
    ds = SliceDataset(pos_meta, channels=ck["channels"], with_mask=True)
    # small batches: CAM needs activations + gradients of the full graph (DenseNet is memory-hungry)
    dl = DataLoader(ds, batch_size=8, num_workers=4, shuffle=False)
    cams = {m: cls(model=model, target_layers=target_layer(model, ck["model"])) for m, cls in METHODS.items()}

    rows, keep_maps = [], {}
    for x, y, mask, idx in tqdm(dl, desc=run):
        x = x.cuda()
        targets = [BinaryClassifierOutputTarget(1)] * len(x)
        with torch.no_grad():
            prob = torch.sigmoid(model(x).squeeze(1)).cpu().numpy()
        maps = {m: c(input_tensor=x, targets=targets) for m, c in cams.items()}  # each (B, 224, 224) in [0, 1]
        xm, mk = x.cpu().numpy(), mask.numpy()
        for b in range(len(x)):
            brain = (np.abs(xm[b]).sum(0) > 0).astype(np.uint8)
            r = dict(row=int(idx[b]), prob=float(prob[b]))
            for m in METHODS:
                cam = maps[m][b] * brain                     # ignore activation outside the head
                h, e, ch = score(cam, mk[b], brain)
                r[f"{m}_hit"], r[f"{m}_energy"] = h, e
                r["chance_energy"] = ch
            rows.append(r)
            keep_maps[int(idx[b])] = {m: maps[m][b].astype(np.float16) for m in METHODS}

    df = pos_meta.join(pd.DataFrame(rows).set_index("row"))
    df.to_csv(C.RESULTS_DIR / f"xai_{run}.csv", index=False)
    summary = {"run": run, "n_slices": len(df), "chance_energy": df.chance_energy.mean()}
    for m in METHODS:
        summary[f"{m} hit"] = df[f"{m}_hit"].mean()
        summary[f"{m} energy"] = df[f"{m}_energy"].mean()
    big = df[df.lesion_area >= C.REGULAR_RANGE[0]]
    for m in METHODS:
        summary[f"{m} hit (area>=1000)"] = big[f"{m}_hit"].mean()
    return summary, df, keep_maps, ds


def overlay_figure(df, maps, ds, run, picks, fname):
    """Original FLAIR | Grad-CAM | Grad-CAM++ | Layer-CAM, white GT contour on each."""
    fig, axes = plt.subplots(len(picks), 4, figsize=(13, 3.4 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, (row, title) in enumerate(picks):
        x, _, mask, _ = ds[row]
        flair = x[0].numpy()
        flair = (flair - flair.min()) / (np.ptp(flair) + 1e-8)
        cnts, _ = cv2.findContours(mask.numpy().astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rec = df.iloc[row]
        panels = [("FLAIR", None)] + [(m, maps[row][m].astype(np.float32)) for m in METHODS]
        for c, (name, cam) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(flair, cmap="gray")
            if cam is not None:
                ax.imshow(cam, cmap="jet", alpha=0.45)
                py, px = np.unravel_index(np.argmax(cam * (flair > 0)), cam.shape)
                ok = rec[f"{name}_hit"] == 1
                ax.plot(px, py, marker="x", color="lime" if ok else "red", ms=12, mew=3)
                name = f"{name}\n{'HIT' if ok else 'MISS'}  energy {rec[f'{name}_energy']:.2f}"
            for cn in cnts:
                ax.plot(cn[:, 0, 0], cn[:, 0, 1], color="white", lw=1.4)
            ax.set_title(name if c else f"{title}\n{rec.patient_id} z={rec.slice_z} area={rec.lesion_area}px", fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{run}: white = ground truth, green x = hit, red x = miss", fontsize=10)
    fig.tight_layout()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / fname, dpi=130)
    plt.close(fig)


def pick_examples(df):
    """(1) large tumour, all methods hit; (2) Grad-CAM misses but Grad-CAM++ hits; (3) a small lesion."""
    picks = []
    big = df[(df.lesion_area > 3000) & (df["Grad-CAM_hit"] == 1) & (df["Grad-CAM++_hit"] == 1) & (df["Layer-CAM_hit"] == 1)]
    if len(big):
        picks.append((int(big.sort_values("Grad-CAM_energy", ascending=False).index[0]), "Large tumour - all hit"))
    sw = df[(df["Grad-CAM_hit"] == 0) & (df["Grad-CAM++_hit"] == 1) & (df.prob > 0.5) & (df.lesion_area > 300)]
    if len(sw):
        picks.append((int(sw.sort_values("lesion_area", ascending=False).index[0]), "Grad-CAM off-peak, Grad-CAM++ hits"))
    small = df[(df.lesion_area < 300) & (df.prob > 0.5)]
    if len(small):
        picks.append((int(small.sort_values("Grad-CAM++_energy", ascending=False).index[0]), "Small lesion"))
    return picks


def main():
    runs = sys.argv[1:] or list(C.MODELS)
    for run in runs:
        s, df, maps, ds = run_model(run)
        s = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in s.items()}
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
        json.dump(s, open(C.RESULTS_DIR / f"xai_summary_{run}.json", "w"), indent=2)  # one file per model
        overlay_figure(df, maps, ds, run, pick_examples(df), f"xai_examples_{run}.png")
        del maps
        torch.cuda.empty_cache()
    # combined table of the three main backbones (whatever has been computed so far)
    done = [json.load(open(p)) for r in C.MODELS if (p := C.RESULTS_DIR / f"xai_summary_{r}.json").exists()]
    pd.DataFrame(done).to_csv(C.RESULTS_DIR / "xai_summary.csv", index=False)


if __name__ == "__main__":
    main()
