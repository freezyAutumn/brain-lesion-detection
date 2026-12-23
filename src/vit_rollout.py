"""Phase 6.4 - Attention Rollout for the ViT-Tiny control model.

Rollout (Abnar & Zuidema 2020): average the heads of every block, add the residual
(0.5 A + 0.5 I), renormalise rows, multiply the blocks together; the [CLS] row over the
196 patches is the 14x14 map, upsampled to 224x224. Scored exactly like the CAMs
(xai_regions.py) on every TEST slice with a lesion: WT / TC / ET hit, energy, Dice, centroid distance.

Run:  python src/vit_rollout.py
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as C
from data import SliceDataset, load_meta
from evaluate import load_ckpt
from xai_regions import centroid_dist, region_masks, score, summarise

RUN = "vit_tiny"


class Rollout:
    def __init__(self, model):
        self.model, self.attn = model, []
        for blk in model.blocks:
            blk.attn.fused_attn = False          # timm then computes softmax(QK^T) explicitly
            blk.attn.attn_drop.register_forward_hook(lambda m, i, o: self.attn.append(o.detach().float()))

    @torch.no_grad()
    def __call__(self, x):
        self.attn = []
        self.model(x)
        n = self.attn[0].shape[-1]
        eye = torch.eye(n, device=x.device)
        r = eye.expand(len(x), n, n)
        for a in self.attn:
            a = 0.5 * a.mean(1) + 0.5 * eye
            a = a / a.sum(-1, keepdim=True)
            r = a @ r
        cls = r[:, 0, 1:]                                   # [CLS] -> 196 patches
        g = int(cls.shape[1] ** 0.5)
        m = F.interpolate(cls.reshape(-1, 1, g, g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return m[:, 0].cpu().numpy()


def load_model():
    model, ck = load_ckpt(RUN)
    return model.float(), ck


def main():
    model, ck = load_model()
    roll = Rollout(model)
    pos = load_meta("test").query("label == 1").reset_index(drop=True)
    dl = DataLoader(SliceDataset(pos, channels=ck["channels"], with_seg=True), batch_size=32, num_workers=4)
    rows = []
    for x, _, seg, idx in tqdm(dl, desc="rollout"):
        x = x.cuda()
        maps = roll(x)
        xm, sg = x.cpu().numpy(), seg.numpy()
        for b in range(len(x)):
            brain = np.abs(xm[b]).sum(0) > 0
            cam = maps[b] * brain
            cam = cam / (cam.max() + 1e-8)
            for reg, mask in region_masks(sg[b]).items():
                present = bool(mask.any())
                h, e, d = score(cam, mask) if present else (np.nan, np.nan, np.nan)
                rows.append(dict(row=int(idx[b]), config="Rollout@14x14", region=reg, present=present,
                                 hit=h, energy=e, dice=d, dist=centroid_dist(cam, mask) if present else np.nan))
    df = pd.DataFrame(rows).merge(pos[["patient_id", "slice_z", "lesion_area", "tc_area", "et_area"]],
                                  left_on="row", right_index=True)
    df.to_csv(C.RESULTS_DIR / f"xai_regions_{RUN}.csv", index=False)
    s = summarise(df, RUN)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
