"""Phase 6.1 - detection metrics by lesion size, calibration, patient bootstrap CIs and paired tests.

No retraining: everything is computed from the saved test predictions
(results/**/test_pred_<run>.csv) and per-slice localisation scores (results/**/xai_regions_<run>.csv).

Outputs (results/stats/):
  detection_by_size.csv   Recall, Specificity, Precision, F1, Bal. Acc., AUC, PR-AUC, MCC, ECE, Brier
                          for all slices and for positives <50 / 50-200 / >200 px (+ all negatives)
  detection_ci.csv        AUC, PR-AUC, F1 with 95% CI, 1,000 bootstrap resamples of test PATIENTS
  localisation_ci.csv     Hit / Dice / energy with 95% CI, same patient bootstrap
  tests.csv               DeLong (AUC), McNemar (paired hit), Wilcoxon (paired Dice, patient hit rate)
  spearman.csv            log(lesion area) vs Dice / centroid distance; MS3SEG slice position vs probability

Run:  python src/stats.py
"""
import json

import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

import config as C

R = C.PROJECT_DIR / "results"
OUT = R / "stats"
N_BOOT = 1000
RNG = np.random.default_rng(C.SEED)

# (label, results folder, run, eval json with the validation threshold)
DET = [("ResNet-18", R, "resnet18", "eval_main.json"),
       ("DenseNet-121", R, "densenet121", "eval_main.json"),
       ("ConvNeXt-Tiny", R, "convnext_tiny", "eval_main.json"),
       ("ViT-Tiny", R, "vit_tiny", "eval_vit_tiny.json"),
       ("DenseNet-121 crop", R / "crop", "densenet121", "eval_densenet121.json"),
       ("MS DenseNet-121", R / "ms", "densenet121", "eval_densenet121.json"),
       ("MS ResNet-18", R / "ms", "resnet18", "eval_resnet18.json"),
       ("MS DenseNet-121 crop", R / "ms_crop", "densenet121", "eval_densenet121.json")]
# localisation runs: (label, folder, run)
LOC = [("ResNet-18", R, "resnet18"), ("DenseNet-121", R, "densenet121"), ("ConvNeXt-Tiny", R, "convnext_tiny"),
       ("ViT-Tiny", R, "vit_tiny"), ("DenseNet-121 crop", R / "crop", "densenet121"),
       ("MS DenseNet-121", R / "ms", "densenet121"), ("MS DenseNet-121 crop", R / "ms_crop", "densenet121")]
SIZE_BUCKETS = {"all": (1, 1e9), "<50px": (1, 50), "50-200px": (50, 200), ">200px": (200, 1e9)}


# ---------------------------------------------------------------- helpers
def load_pred(folder, run, ej):
    f = folder / f"test_pred_{run}.csv"
    if not f.exists():
        return None, None
    thr = next(r["threshold"] for r in json.load(open(folder / ej)) if r["run"] == run)
    return pd.read_csv(f, dtype={"patient_id": str}), thr


def ece(y, p, bins=15):
    """Expected calibration error, equal-width probability bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def det_scores(y, p, pred):
    return dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                recall=recall_score(y, pred), specificity=float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                precision=precision_score(y, pred, zero_division=0), f1=f1_score(y, pred),
                balanced_acc=balanced_accuracy_score(y, pred), auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), mcc=matthews_corrcoef(y, pred),
                ece=ece(y, p), brier=float(np.mean((p - y) ** 2)))


def patient_index(pids):
    """Row indices grouped by patient, for resampling patients."""
    codes, uniq = pd.factorize(pids)
    return [np.flatnonzero(codes == k) for k in range(len(uniq))]


def boot_rows(groups):
    """One bootstrap resample of patients -> concatenated row indices."""
    pick = RNG.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in pick])


def ci(vals):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- DeLong (Sun & Xu 2014 fast version)
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs on the same slices."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    v01, v10, aucs = [], [], []
    for p in preds:
        x, yy = p[pos], p[neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.array(v01)) / m + np.cov(np.array(v10)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * ss.norm.sf(abs(z)))


def mcnemar(a, b):
    """Exact McNemar on paired binary outcomes a (reference) and b (new)."""
    n01 = int(((a == 0) & (b == 1)).sum())   # gained by b
    n10 = int(((a == 1) & (b == 0)).sum())   # lost by b
    p = ss.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


# ---------------------------------------------------------------- 1 detection by size + CI
def detection():
    rows, cis = [], []
    for lab, folder, run, ej in DET:
        df, thr = load_pred(folder, run, ej)
        if df is None:
            print("skip", lab); continue
        y, p, pred, a = df.label.values, df.prob.values, df.pred.values, df.lesion_area.values
        for b, (lo, hi) in SIZE_BUCKETS.items():
            sel = (y == 0) | ((a >= lo) & (a < hi))
            rows.append(dict(model=lab, bucket=b, threshold=thr, **det_scores(y[sel], p[sel], pred[sel])))
        groups = patient_index(df.patient_id.values)
        bs = []
        for _ in range(N_BOOT):
            i = boot_rows(groups)
            if y[i].min() == y[i].max():
                continue
            bs.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]), f1_score(y[i], pred[i]),
                       recall_score(y[i], pred[i])))
        bs = np.array(bs)
        full = (roc_auc_score(y, p), average_precision_score(y, p), f1_score(y, pred), recall_score(y, pred))
        r = dict(model=lab, n_patients=len(groups), n_boot=len(bs))
        for k, (name, v) in enumerate(zip(("auc", "pr_auc", "f1", "recall"), full)):
            r[name], (r[f"{name}_lo"], r[f"{name}_hi"]) = v, ci(bs[:, k])
        cis.append(r)
    pd.DataFrame(rows).to_csv(OUT / "detection_by_size.csv", index=False)
    pd.DataFrame(cis).to_csv(OUT / "detection_ci.csv", index=False)
    print(pd.DataFrame(cis).round(3).to_string(index=False))


# ---------------------------------------------------------------- 2 localisation CI
def load_loc(folder, run):
    f = folder / f"xai_regions_{run}.csv"
    return pd.read_csv(f, dtype={"patient_id": str}) if f.exists() else None


def localisation():
    out = []
    for lab, folder, run in LOC:
        df = load_loc(folder, run)
        if df is None:
            print("skip", lab); continue
        df = df[df.present.astype(bool)]
        for sub, sel in {"all": df.lesion_area > 0, "<200px": df.lesion_area < 200,
                         "<50px": df.lesion_area < C.TINY_MAX}.items():
            for (cfg, reg), g in df[sel].groupby(["config", "region"], sort=False):
                # per-patient sums -> fast weighted bootstrap
                pp = g.groupby("patient_id").agg(n=("hit", "size"), hit=("hit", "sum"), dice=("dice", "sum"),
                                                 energy=("energy", "sum"))
                w = RNG.multinomial(len(pp), np.full(len(pp), 1 / len(pp)), size=N_BOOT)
                r = dict(model=lab, subset=sub, config=cfg, region=reg, n_slices=len(g), n_patients=len(pp))
                for m in ("hit", "dice", "energy"):
                    b = (w @ pp[m].values) / (w @ pp.n.values)
                    r[m], (r[f"{m}_lo"], r[f"{m}_hi"]) = float(g[m].mean()), ci(b)
                if "dist" in g:
                    r["dist"] = float(g.dist.mean())
                out.append(r)
    pd.DataFrame(out).to_csv(OUT / "localisation_ci.csv", index=False)


# ---------------------------------------------------------------- 3 paired tests
def tests():
    out = []
    # DeLong: model pairs on the same test slices
    preds = {lab: load_pred(f, r, ej)[0] for lab, f, r, ej in DET}
    key = ["patient_id", "slice_z"]
    pairs = [("DenseNet-121", "ResNet-18"), ("ConvNeXt-Tiny", "DenseNet-121"), ("ConvNeXt-Tiny", "ResNet-18"),
             ("ViT-Tiny", "DenseNet-121"), ("DenseNet-121 crop", "DenseNet-121"),
             ("MS DenseNet-121", "MS ResNet-18"), ("MS DenseNet-121 crop", "MS DenseNet-121")]
    for a, b in pairs:
        if preds.get(a) is None or preds.get(b) is None:
            continue
        m = preds[a][key + ["label", "prob"]].merge(preds[b][key + ["label", "prob"]], on=key, suffixes=("_a", "_b"))
        assert (m.label_a == m.label_b).all()
        auc_a, auc_b, z, p = delong(m.label_a.values, m.prob_a.values, m.prob_b.values)
        out.append(dict(test="DeLong AUC", a=a, b=b, subset="all", n=len(m), value_a=auc_a, value_b=auc_b,
                        stat=z, p=p))

    # paired localisation: tight crop vs resize, 14x14 Layer-CAM vs 7x7 Grad-CAM
    base, crop = load_loc(R, "densenet121"), load_loc(R / "crop", "densenet121")
    msb, msc = load_loc(R / "ms", "densenet121"), load_loc(R / "ms_crop", "densenet121")
    comps = [("BraTS tight crop vs resize, Grad-CAM 7x7", base, "Grad-CAM@L4", crop, "Grad-CAM@L4", "WT"),
             ("BraTS Layer-CAM 14x14 vs Grad-CAM 7x7", base, "Grad-CAM@L4", base, "Layer-CAM@DB3", "WT"),
             ("BraTS crop + Layer-CAM 14x14 vs resize + Grad-CAM 7x7", base, "Grad-CAM@L4", crop, "Layer-CAM@DB3", "WT"),
             ("MS3SEG tight crop vs resize, Grad-CAM 7x7", msb, "Grad-CAM@L4", msc, "Grad-CAM@L4", "Lesion"),
             ("MS3SEG Layer-CAM 14x14 vs Grad-CAM 7x7", msb, "Grad-CAM@L4", msb, "Layer-CAM@DB3", "Lesion")]
    for name, da, ca, db, cb, reg in comps:
        A = da[(da.config == ca) & (da.region == reg) & da.present.astype(bool)]
        B = db[(db.config == cb) & (db.region == reg) & db.present.astype(bool)]
        m = A.merge(B, on=key, suffixes=("_a", "_b"))
        for sub, sel in {"all": m.lesion_area_a > 0, "<200px": m.lesion_area_a < 200,
                         "<50px": m.lesion_area_a < C.TINY_MAX}.items():
            g = m[sel]
            if len(g) < 5:
                continue
            n01, n10, p = mcnemar(g.hit_a.values, g.hit_b.values)
            out.append(dict(test="McNemar hit", a=f"{ca}", b=f"{cb}", comparison=name, subset=sub, n=len(g),
                            value_a=g.hit_a.mean(), value_b=g.hit_b.mean(), stat=f"{n01} gained / {n10} lost", p=p))
            d = g.dice_b - g.dice_a
            p = ss.wilcoxon(g.dice_b, g.dice_a).pvalue if (d != 0).any() else 1.0
            out.append(dict(test="Wilcoxon Dice", a=ca, b=cb, comparison=name, subset=sub, n=len(g),
                            value_a=g.dice_a.mean(), value_b=g.dice_b.mean(), stat=float(d.median()), p=float(p)))
            pp = g.groupby("patient_id")[["hit_a", "hit_b"]].mean()
            d = pp.hit_b - pp.hit_a
            p = ss.wilcoxon(pp.hit_b, pp.hit_a).pvalue if (d != 0).any() else 1.0
            out.append(dict(test="Wilcoxon patient hit rate", a=ca, b=cb, comparison=name, subset=sub, n=len(pp),
                            value_a=pp.hit_a.mean(), value_b=pp.hit_b.mean(), stat=float(d.median()), p=float(p)))
    t = pd.DataFrame(out)
    t.to_csv(OUT / "tests.csv", index=False)
    print(t.drop(columns=["stat"]).round(4).to_string(index=False))


# ---------------------------------------------------------------- 4 Spearman
def spearman():
    out = []
    for lab, folder, run in LOC:
        df = load_loc(folder, run)
        if df is None:
            continue
        reg = "Lesion" if "MS" in lab else "WT"
        for cfg, g in df[(df.region == reg) & df.present.astype(bool)].groupby("config", sort=False):
            x = np.log(g.lesion_area.clip(lower=1))
            for m in ("dice", "dist"):
                if m in g and g[m].notna().any():
                    r, p = ss.spearmanr(x, g[m], nan_policy="omit")
                    out.append(dict(model=lab, config=cfg, x="log(lesion area)", y=m, n=len(g), rho=r, p=p))
    # MS3SEG: does the probability follow the slice position?
    for lab, folder, run, ej in DET:
        if not lab.startswith("MS") and lab != "DenseNet-121":
            continue
        df, _ = load_pred(folder, run, ej)
        df["rel_z"] = df.slice_z / (df.groupby("patient_id").slice_z.transform("max") + 1)
        for sub, g in {"all": df, "no-lesion slices": df[df.label == 0], "lesion slices": df[df.label == 1]}.items():
            r, p = ss.spearmanr(g.rel_z, g.prob)
            out.append(dict(model=lab, config="", x="relative slice position", y=f"probability ({sub})",
                            n=len(g), rho=r, p=p))
    s = pd.DataFrame(out)
    s.to_csv(OUT / "spearman.csv", index=False)
    print(s.round(4).to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    detection()
    localisation()
    tests()
    spearman()


if __name__ == "__main__":
    main()
