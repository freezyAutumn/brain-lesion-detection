"""Phase 1.1 - extra metrics suited to unbalanced data, no retraining.

Reads the saved test-set probabilities (results/**/test_pred_<run>.csv) and the
threshold that evaluate.py picked on the validation set (best F1), then adds
Balanced Accuracy, PR-AUC, MCC, Precision and F1 next to AUC / Sensitivity / Specificity.

Also writes a threshold trade-off table for DenseNet-121: best-F1 threshold vs
high-sensitivity thresholds 0.3 and 0.2.

Run:  python src/metrics_extra.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, roc_auc_score)

import config as C

BASE = C.PROJECT_DIR / "results"

# (label shown in tables, results folder, run name, eval json, optional row filter)
RUNS = [
    ("ResNet-18", BASE, "resnet18", "eval_main.json", None),
    ("DenseNet-121", BASE, "densenet121", "eval_main.json", None),
    ("ConvNeXt-Tiny", BASE, "convnext_tiny", "eval_main.json", None),
    ("FLAIR only", BASE, "resnet18_flair", "eval_resnet18_flair_resnet18_t1gd_resnet18_t2w.json", None),
    ("T1gd only", BASE, "resnet18_t1gd", "eval_resnet18_flair_resnet18_t1gd_resnet18_t2w.json", None),
    ("T2w only", BASE, "resnet18_t2w", "eval_resnet18_flair_resnet18_t1gd_resnet18_t2w.json", None),
    ("DenseNet-121 crop", BASE / "crop", "densenet121", "eval_densenet121.json", None),
    ("DenseNet-121 10%", BASE / "frac10", "densenet121", "eval_densenet121.json", None),
    # model trained on the 10 % data, scored only on the slices of the 25 % test set
    ("DenseNet-121 10% on 25% test", BASE / "frac10", "densenet121", "eval_densenet121.json", 0.25),
    # second dataset: MS3SEG
    ("MS DenseNet-121", BASE / "ms", "densenet121", "eval_densenet121.json", None),
    ("MS ResNet-18", BASE / "ms", "resnet18", "eval_resnet18.json", None),
    ("MS DenseNet-121 crop", BASE / "ms_crop", "densenet121", "eval_densenet121.json", None),
]


def scores(y, p, thr, area, pred=None):
    """All classification metrics for one threshold.

    pred: the decisions saved by evaluate.py at full precision. Pass it for the original
    threshold, because the CSV stores rounded probabilities and a slice lying exactly
    on the threshold could otherwise flip.
    """
    if pred is None:
        pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tiny = (y == 1) & (area < C.TINY_MAX)
    reg = (y == 1) & (area >= C.REGULAR_RANGE[0]) & (area <= C.REGULAR_RANGE[1])
    return dict(threshold=thr, n_slices=len(y), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                f1=f1_score(y, pred), precision=precision_score(y, pred),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                balanced_acc=balanced_accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
                sens_tiny=float(pred[tiny].mean()), n_tiny=int(tiny.sum()),
                sens_regular=float(pred[reg].mean()), n_regular=int(reg.sum()),
                tp=tp, fn=fn, tn=tn, fp=fp)


def load(folder, run, eval_json):
    df = pd.read_csv(folder / f"test_pred_{run}.csv")
    thr = next(r["threshold"] for r in json.load(open(folder / eval_json)) if r["run"] == run)
    return df, thr


def position_baseline():
    """Image-free control: predict the slice label from slice position and head/brain area only.

    If this reaches the CNN's AUC, a high AUC does not prove the CNN sees the lesion.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    out = []
    for name, f in (("BraTS", C.PROJECT_DIR / "data" / "metadata.csv"),
                    ("MS3SEG", C.PROJECT_DIR / "data" / "ms3seg" / "metadata.csv")):
        m = pd.read_csv(f, dtype={"patient_id": str})
        m["rel_z"] = m.slice_z / (m.groupby("patient_id").slice_z.transform("max") + 1)
        X = ["rel_z", "brain_frac"]
        tr, te = m[m.split == "train"], m[m.split == "test"]
        clf = GradientBoostingClassifier(random_state=0).fit(tr[X], tr.label)
        out.append(dict(dataset=name, auc_position_only=roc_auc_score(te.label, clf.predict_proba(te[X])[:, 1]),
                        n_test=len(te), pos_share=te.label.mean()))
    pd.DataFrame(out).to_csv(BASE / "position_baseline.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))


def main():
    position_baseline()
    rows = []
    for name, folder, run, ej, min_frac in RUNS:
        if not (folder / f"test_pred_{run}.csv").exists():
            print("skip (not run yet):", name)
            continue
        df, thr = load(folder, run, ej)
        if min_frac is not None:
            df = df[df.brain_frac >= min_frac]
        r = scores(df.label.values, df.prob.values, thr, df.lesion_area.values, df.pred.values)
        rows.append({"model": name, **r})
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "metrics_extra.csv", index=False)
    print(out[["model", "auc", "pr_auc", "f1", "precision", "sensitivity", "specificity",
               "balanced_acc", "mcc", "sens_tiny"]].round(4).to_string(index=False))

    # threshold trade-off, DenseNet-121 baseline
    df, thr = load(BASE, "densenet121", "eval_main.json")
    y, p, a = df.label.values, df.prob.values, df.lesion_area.values
    tt = pd.DataFrame([{"rule": "best F1 on validation", **scores(y, p, thr, a, df.pred.values)},
                       {"rule": "high sensitivity 0.3", **scores(y, p, 0.3, a)},
                       {"rule": "high sensitivity 0.2", **scores(y, p, 0.2, a)}])
    tt.to_csv(BASE / "threshold_tradeoff_densenet121.csv", index=False)
    print(tt[["rule", "threshold", "sens_tiny", "sensitivity", "specificity", "balanced_acc", "precision"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
