"""Step 3.3 / 3.4 - unified test-set evaluation.

For each checkpoint:
  * pick the F1-optimal threshold on the VALIDATION set,
  * apply it unchanged to the unseen TEST set -> AUC, F1, sensitivity, specificity,
  * split test positives by lesion area: < 50 px (tiny) vs 1000-5000 px (regular).

Run:  python src/evaluate.py resnet18 densenet121 convnext_tiny
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

import config as C
from data import SliceDataset, load_meta
from train import build_model, predict


def load_ckpt(run, device="cuda"):
    ck = torch.load(C.CKPT_DIR / f"{run}.pt", map_location=device, weights_only=False)
    model = build_model(ck["model"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-8, None)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(run):
    model, ck = load_ckpt(run)
    kw = dict(batch_size=128, num_workers=C.NUM_WORKERS, shuffle=False)
    va_meta, te_meta = load_meta("val"), load_meta("test")
    pv, yv = predict(model, DataLoader(SliceDataset(va_meta, channels=ck["channels"]), **kw), "cuda")
    pt, yt = predict(model, DataLoader(SliceDataset(te_meta, channels=ck["channels"]), **kw), "cuda")

    thr = best_f1_threshold(yv, pv)
    pred = (pt >= thr).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())

    te = te_meta.assign(prob=pt, pred=pred)
    te.to_csv(C.RESULTS_DIR / f"test_pred_{run}.csv", index=False)
    pos = te[te.label == 1]
    tiny = pos[pos.lesion_area < C.TINY_MAX]
    reg = pos[(pos.lesion_area >= C.REGULAR_RANGE[0]) & (pos.lesion_area <= C.REGULAR_RANGE[1])]

    res = dict(run=run, val_auc_ckpt=ck["val_auc"], best_epoch=ck["epoch"], threshold=thr,
               test_auc=roc_auc_score(yt, pt), test_f1=f1_score(yt, pred),
               sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
               tp=tp, fn=fn, tn=tn, fp=fp,
               n_tiny=len(tiny), sens_tiny=float(tiny.pred.mean()),
               n_regular=len(reg), sens_regular=float(reg.pred.mean()))
    # finer size curve for the slides
    bins = [1, 50, 200, 500, 1000, 2000, 5000, 1e9]
    labels = ["1-49", "50-199", "200-499", "500-999", "1000-1999", "2000-4999", ">=5000"]
    pos = pos.assign(bucket=pd.cut(pos.lesion_area, bins, right=False, labels=labels))
    res["size_curve"] = {str(k): [int(len(g)), float(g.pred.mean())] for k, g in pos.groupby("bucket", observed=False)}
    return res


def main():
    runs = sys.argv[1:] or list(C.MODELS)
    out = [evaluate(r) for r in runs]
    for r in out:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "size_curve"}))
    tag = "main" if runs == list(C.MODELS) else "_".join(runs)
    json.dump(out, open(C.RESULTS_DIR / f"eval_{tag}.json", "w"), indent=2)
    cols = ["run", "test_auc", "test_f1", "sensitivity", "specificity", "threshold", "n_tiny", "sens_tiny", "n_regular", "sens_regular"]
    pd.DataFrame(out)[cols].to_csv(C.RESULTS_DIR / f"eval_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
