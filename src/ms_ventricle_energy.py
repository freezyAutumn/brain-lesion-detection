"""Where does the MS3SEG heat go? Share of CAM energy on lesions vs ventricles vs normal WMH.

Grad-CAM 7x7 of the MS3SEG DenseNet-121 on every test slice with a lesion. Each share is
compared with the area share of that structure inside the head (what a flat map would give).

Run:  set BL_VARIANT=ms & python src/ms_ventricle_energy.py
"""
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from torch.utils.data import DataLoader

import config as C
from data import SliceDataset, load_meta
from evaluate import load_ckpt

assert C.VARIANT == "ms"


def main():
    model, ck = load_ckpt("densenet121")
    model.float()
    meta = load_meta("test")
    pos = meta[meta.label == 1].reset_index(drop=True)
    dl = DataLoader(SliceDataset(pos, with_seg=True), batch_size=16, shuffle=False)
    rows = []
    with GradCAM(model=model, target_layers=[model.features.norm5]) as cam_fn:
        for x, _, seg, _ in dl:
            maps = cam_fn(input_tensor=x.cuda(), targets=[BinaryClassifierOutputTarget(1)] * len(x))
            for b in range(len(x)):
                head = np.abs(x[b].numpy()).sum(0) > 0
                cam = maps[b] * head
                sg = seg[b].numpy()
                r = {}
                for name, lab in (("lesion", 1), ("normal WMH", 2), ("ventricle", 3)):
                    m = sg == lab
                    r[f"{name} energy"] = (cam * m).sum() / (cam.sum() + 1e-8)
                    r[f"{name} area"] = m.sum() / head.sum()
                rows.append(r)
    df = pd.DataFrame(rows).mean()
    out = pd.DataFrame([{"structure": s, "energy_share": df[f"{s} energy"], "area_share": df[f"{s} area"],
                         "ratio": df[f"{s} energy"] / df[f"{s} area"]} for s in ("lesion", "normal WMH", "ventricle")])
    out.to_csv(C.RESULTS_DIR / "cam_energy_by_structure.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
