r"""Build the extended progress deck (phases 1-3) from the result files.

Output: report\progress_update_v2.pptx   (the first deck is left untouched)
Run:    python src/make_report_v2.py
"""
import json
import re

import pandas as pd
from pptx import Presentation
from pptx.util import Inches

import config as C
from make_report import NAMES, OUT, bullets, fig_size_curve, fig_split, pct, table, title

R = C.PROJECT_DIR / "results"
LOGS = C.PROJECT_DIR / "logs"


def f3(v):
    return f"{v:.3f}"


def cam_ms():
    """CAM time per slice, parsed from the xai_regions log."""
    out = {}
    for line in open(LOGS / "xai_regions.log", encoding="utf-8", errors="ignore"):
        m = re.match(r"(\S+@\S+): ([\d.]+) ms / slice", line.strip())
        if m:
            out.setdefault(m.group(1), float(m.group(2)))   # first block in the log = DenseNet
    return out


QUESTIONS = ["Which second dataset for the 'various datasets' task?",
             "Keep the 25% filter as the main setting, or switch to 10%?",
             "Report patient-level detection as well as slice-level?"]


def build(questions=QUESTIONS):
    """Slides 1-9; returns the Presentation so later decks can append slides."""
    meta = pd.read_csv(C.META_FILE)
    split = pd.read_csv(C.SPLIT_FILE)
    ex = pd.read_csv(R / "metrics_extra.csv").set_index("model")
    thr = pd.read_csv(R / "threshold_tradeoff_densenet121.csv")
    xai = pd.read_csv(R / "xai_summary.csv")
    reg = pd.concat([pd.read_csv(R / f"xai_regions_summary_{r}.csv") for r in ("densenet121", "resnet18")])
    reg_crop = pd.read_csv(R / "crop" / "xai_regions_summary_densenet121.csv")
    occ = pd.read_csv(R / "occlusion_summary_densenet121.csv")
    ev = json.load(open(R / "eval_main.json"))
    t = fig_split(); fig_size_curve(ev)

    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------------- 1 data
    s = prs.slides.add_slide(blank)
    title(s, "1. Data: patient-level split & 2D slices",
          "MSD Task01 / BraTS - FLAIR + T1gd + T2w stacked as 3 channels, 224x224")
    s.shapes.add_picture(str(OUT / "split.png"), Inches(0.5), Inches(1.6), width=Inches(7.2))
    pts = meta.groupby("split").patient_id.nunique()
    df = pd.DataFrame({"Split": ["Train", "Val", "Test", "Total"],
                       "Patients": [*(split.split.value_counts()[k] for k in ("train", "val", "test")), len(split)],
                       "With slices": [*(pts[k] for k in ("train", "val", "test")), meta.patient_id.nunique()],
                       "Slices": [*(t.sum(axis=1).astype(int)), int(t.values.sum())],
                       "Lesion": [*t[1].astype(int), int(t[1].sum())],
                       "No lesion": [*t[0].astype(int), int(t[0].sum())]})
    table(s, df, 7.9, 1.7, 5.0, 2.0, 12)
    bullets(s, ["70/15/15 split on patient IDs",
                f"{len(split) - meta.patient_id.nunique()} patients have no slice above the 25% brain-area filter",
                f"Positive slices: {pct(t[1].sum() / t.values.sum())}"],
            7.9, 4.1, 5.0, 3.0, 13)

    # ---------------------------------------------------------------- 2 preprocessing
    s = prs.slides.add_slide(blank)
    title(s, "2. Preprocessing pipeline", "Same pipeline for every model; numbers after each step")
    pos, neg = int(t[1].sum()), int(t[0].sum())
    steps = pd.DataFrame([
        ["0", "Raw MSD Task01 volumes", "240x240x155, 4 sequences", "484", "75,020"],
        ["1", "Sequence selection", "FLAIR + T1gd + T2w as 3 channels", "484", "75,020"],
        ["2", "Z-score per patient and sequence", "3D brain mask, voxel ≠ 0; background stays 0", "484", "75,020"],
        ["3", "Axial slicing + brain-area filter", "keep slices with brain ≥ 25% of the slice", f"{meta.patient_id.nunique()}", f"{len(meta):,}"],
        ["4", "Binary label", f"WT > 0 → 1: {pos:,} pos / {neg:,} neg", f"{meta.patient_id.nunique()}", f"{len(meta):,}"],
        ["5", "Resize to 224x224", "images bilinear, masks nearest-neighbour", f"{meta.patient_id.nunique()}", f"{len(meta):,}"],
        ["6", "Patient-level split, seed 42", "70 / 15 / 15 → " + " / ".join(str(split.split.value_counts()[k]) for k in ("train", "val", "test")) + " patients",
         f"{meta.patient_id.nunique()}", " / ".join(f"{int(t.sum(axis=1)[k]):,}" for k in ("train", "val", "test"))],
    ], columns=["Step", "Operation", "Parameters", "Patients", "Slices"])
    tb = table(s, steps, 0.5, 1.6, 12.3, 4.2, 12)
    for j, w in enumerate([0.7, 3.4, 4.6, 1.2, 2.4]):
        tb.columns[j].width = Inches(w)
    bullets(s, ["The split is fixed per patient before any slice is used, so step order does not change the sets",
                "Lesion area for the size analysis is counted on the original 240x240 grid"],
            0.5, 6.1, 12.3, 1.2, 13)

    # ---------------------------------------------------------------- 3 detection
    s = prs.slides.add_slide(blank)
    title(s, "3. Lesion detection: 3 backbones, metrics for unbalanced data",
          "Decision threshold chosen on validation by best F1")
    cols = lambda r: {"AUC": f3(r.auc), "PR-AUC": f3(r.pr_auc), "F1": f3(r.f1), "Precision": pct(r.precision),
                      "Sensitivity": pct(r.sensitivity), "Specificity": pct(r.specificity),
                      "Bal. Acc.": pct(r.balanced_acc), "MCC": f3(r.mcc),
                      "Sens. <50px": pct(r.sens_tiny), "Sens. 1k-5k px": pct(r.sens_regular)}
    df = pd.DataFrame([{"Model": m, **cols(ex.loc[m])} for m in ("ResNet-18", "DenseNet-121", "ConvNeXt-Tiny")])
    table(s, df, 0.4, 1.6, 12.5, 1.6, 12)
    s.shapes.add_picture(str(OUT / "size_curve.png"), Inches(0.5), Inches(3.5), width=Inches(6.8))
    best_mcc = ex.loc[["ResNet-18", "DenseNet-121", "ConvNeXt-Tiny"], "mcc"].idxmax()
    bullets(s, [f"Best MCC and balanced accuracy: {best_mcc}",
                "PR-AUC is close to 1 for all models because 82% of test slices are positive",
                "Specificity and MCC separate the models more than AUC",
                "Every model drops on lesions under 50 px"],
            7.5, 3.6, 5.4, 3.6, 13)

    # ---------------------------------------------------------------- 4 threshold trade-off
    s = prs.slides.add_slide(blank)
    title(s, "4. Threshold trade-off: DenseNet-121", "Lowering the threshold to recover tiny lesions")
    df = pd.DataFrame([{"Threshold": f"{r.rule}: {r.threshold:.2f}" if "best" in r.rule else f"{r.threshold:.2f}",
                        "Sens. <50px": pct(r.sens_tiny), "Sensitivity": pct(r.sensitivity),
                        "Specificity": pct(r.specificity), "Bal. Acc.": pct(r.balanced_acc),
                        "Precision": pct(r.precision), "False positives": int(r.fp), "Missed lesions": int(r.fn)}
                       for r in thr.itertuples()])
    table(s, df, 0.5, 1.6, 12.3, 1.8, 13)
    b, lo = thr.iloc[0], thr.iloc[-1]
    bullets(s, [f"Threshold {b.threshold:.2f} → 0.20: tiny-lesion recall {pct(b.sens_tiny)} → {pct(lo.sens_tiny)}, "
                f"specificity {pct(b.specificity)} → {pct(lo.specificity)}",
                f"{int(lo.fp - b.fp)} extra false-positive slices for {int(b.fn - lo.fn)} extra detected lesion slices",
                "Balanced accuracy goes down: the gain on tiny lesions does not pay for the lost specificity"],
            0.5, 3.8, 12.3, 2.5, 14)

    # ---------------------------------------------------------------- 5 localisation WT (3 backbones)
    s = prs.slides.add_slide(blank)
    title(s, "5. Weak localisation: Grad-CAM vs Grad-CAM++ vs Layer-CAM", "All test slices with a lesion, whole tumour")
    rows = []
    for _, r in xai.iterrows():
        for m in ["Grad-CAM", "Grad-CAM++", "Layer-CAM"]:
            rows.append({"Model": NAMES[r.run], "Method": m, "Pointing hit": pct(r[f"{m} hit"]),
                         "Hit, area ≥1000px": pct(r[f"{m} hit (area>=1000)"]),
                         "Energy-in-mask": pct(r[f"{m} energy"]), "Chance energy": pct(r.chance_energy)})
    table(s, pd.DataFrame(rows), 0.4, 1.5, 6.6, 4.6, 10)
    loc = xai.loc[xai["Grad-CAM++ hit"].idxmax()]
    bullets(s, [f"Best localisation: {NAMES[loc.run]}; ConvNeXt-Tiny, the best classifier, localises worst",
                "CAM variants differ little on the same backbone; energy-in-mask is 2-3x chance"],
            0.4, 6.2, 6.6, 1.2, 11)
    s.shapes.add_picture(str(C.FIG_DIR / f"xai_examples_{loc.run}.png"), Inches(7.15), Inches(1.45), width=Inches(5.95))

    # ---------------------------------------------------------------- 6 sub-regions
    s = prs.slides.add_slide(blank)
    title(s, "6. Localisation by tumour sub-region: WT / TC / ET",
          "Same heat-maps, last layer; TC and ET scored only on slices that contain them")
    a = reg[(reg.subset == "all") & reg.config.str.endswith("@L4")]
    piv = []
    for (run, cfg), g in a.groupby(["run", "config"], sort=False):
        g = g.set_index("region")
        piv.append({"Model": NAMES[run], "Method": cfg.split("@")[0],
                    **{f"Hit {k}": pct(g.loc[k, "hit"]) for k in ("WT", "TC", "ET")},
                    **{f"Patient hit {k}": pct(g.loc[k, "hit_per_patient"]) for k in ("WT", "TC", "ET")},
                    **{f"Dice {k}": f3(g.loc[k, "dice"]) for k in ("WT", "TC", "ET")}})
    table(s, pd.DataFrame(piv), 0.3, 1.5, 12.7, 3.0, 10)
    n = a.drop_duplicates("region").set_index("region")
    en = a[a.run == "densenet121"].groupby("region").energy.mean()
    bullets(s, [f"Slices: WT {int(n.loc['WT','n_slices']):,}, TC {int(n.loc['TC','n_slices']):,}, "
                f"ET {int(n.loc['ET','n_slices']):,}; {int(n.loc['WT','n_patients'])} test patients",
                f"DenseNet-121 energy-in-mask: WT {pct(en['WT'])}, TC {pct(en['TC'])}, ET {pct(en['ET'])}",
                "Patient hit = mean of each patient's slice hit rate"],
            0.5, 4.8, 12.3, 2.4, 13)

    # ---------------------------------------------------------------- 7 preprocessing ablation
    s = prs.slides.add_slide(blank)
    title(s, "7. Preprocessing ablation: DenseNet-121", "Same patients, same split, same training recipe")
    var = [("Baseline 25%", "DenseNet-121"), ("Tight crop", "DenseNet-121 crop"),
           ("10% filter", "DenseNet-121 10%"), ("10% model, 25% test", "DenseNet-121 10% on 25% test")]
    df = pd.DataFrame([{"Setting": lab, "Test slices": f"{int(ex.loc[k,'n_slices']):,}",
                        "Neg. share": pct(ex.loc[k, "n_neg"] / ex.loc[k, "n_slices"]),
                        "AUC": f3(ex.loc[k, "auc"]), "Sensitivity": pct(ex.loc[k, "sensitivity"]),
                        "Specificity": pct(ex.loc[k, "specificity"]), "Bal. Acc.": pct(ex.loc[k, "balanced_acc"]),
                        "MCC": f3(ex.loc[k, "mcc"]), "Sens. <50px": pct(ex.loc[k, "sens_tiny"])}
                       for lab, k in var if k in ex.index])
    table(s, df, 0.4, 1.5, 12.5, 2.2, 12)
    loc_rows = []
    for lab, d in (("Baseline 25%", reg[reg.run == "densenet121"]), ("Tight crop", reg_crop)):
        g = d[(d.config == "Grad-CAM@L4") & (d.region == "WT")].set_index("subset")
        loc_rows.append({"Setting": lab, "Hit all": pct(g.loc["all", "hit"]), "Dice all": f3(g.loc["all", "dice"]),
                         "Hit <50px": pct(g.loc["<50px", "hit"]), "Dice <50px": f3(g.loc["<50px", "dice"])})
    table(s, pd.DataFrame(loc_rows), 0.4, 4.1, 7.0, 1.2, 12)
    bullets(s, ["Grad-CAM, last layer, whole tumour"], 0.4, 5.4, 7.0, 0.5, 11)
    b0, c0 = ex.loc["DenseNet-121"], ex.loc["DenseNet-121 crop"]
    f10, f25 = ex.loc["DenseNet-121 10%"], ex.loc["DenseNet-121 10% on 25% test"]
    gb = float(loc_rows[0]["Hit all"].rstrip("%")); gc = float(loc_rows[1]["Hit all"].rstrip("%"))
    bullets(s, [f"Tight crop: classification unchanged, AUC {f3(b0.auc)} → {f3(c0.auc)}; "
                f"Grad-CAM hit +{gc - gb:.1f} points",
                f"10% filter: specificity {pct(f10.specificity)} on its own test set, "
                f"but {pct(f25.specificity)} on the 25% test slices",
                "The 10% gain comes from easier negative slices, not from a better model",
                "Neither setting helps lesions under 50 px"],
            7.7, 4.0, 5.3, 3.2, 13)

    # ---------------------------------------------------------------- 8 shallow layers + occlusion
    s = prs.slides.add_slide(blank)
    title(s, "8. Small lesions: shallower CAM layers and occlusion",
          f"DenseNet-121, test slices with lesion < 200 px, whole tumour")
    ms = cam_ms()
    d = reg[(reg.run == "densenet121") & (reg.region == "WT")]
    rows = []
    for cfg in ["Grad-CAM@L4", "Layer-CAM@L4", "Grad-CAM@DB3", "Grad-CAM++@DB3", "Layer-CAM@DB3", "Layer-CAM@DB3+L4"]:
        g = d[d.config == cfg].set_index("subset")
        rows.append({"Map": cfg.replace("@L4", " 7x7").replace("@DB3+L4", " 14x14 + 7x7").replace("@DB3", " 14x14"),
                     "Hit <200px": pct(g.loc["<200px", "hit"]), "Dice <200px": f3(g.loc["<200px", "dice"]),
                     "Hit <50px": pct(g.loc["<50px", "hit"]), "Dice <50px": f3(g.loc["<50px", "dice"]),
                     "ms / slice": f"{ms.get(cfg, float('nan')):.0f}"})
    o = occ[occ.region == "WT"]
    for cfg in ["Occlusion 32/16", "Occlusion 16/8"]:
        g = o[o.config == cfg].set_index("subset")
        rows.append({"Map": cfg.replace("/", " px, stride "), "Hit <200px": pct(g.loc["<200px", "hit"]),
                     "Dice <200px": f3(g.loc["<200px", "dice"]), "Hit <50px": pct(g.loc["<50px", "hit"]),
                     "Dice <50px": f3(g.loc["<50px", "dice"]), "ms / slice": f"{g.loc['<200px', 'ms_per_slice']:.0f}"})
    table(s, pd.DataFrame(rows), 0.4, 1.5, 6.8, 4.4, 11)
    n200 = int(o[(o.subset == "<200px")].n_slices.iloc[0]); n50 = int(o[(o.subset == "<50px")].n_slices.iloc[0])
    bullets(s, [f"{n200} slices under 200 px, {n50} under 50 px"], 0.4, 6.1, 6.8, 0.6, 11)
    s.shapes.add_picture(str(C.FIG_DIR / "small_lesion_maps_densenet121.png"), Inches(7.35), Inches(1.5), width=Inches(5.75))
    hit = {r["Map"]: float(r["Hit <200px"].rstrip("%")) for r in rows}
    dice = {r["Map"]: float(r["Dice <200px"]) for r in rows}
    bullets(s, [f"Layer-CAM at 14x14 doubles the small-lesion hit of Grad-CAM 7x7: "
                f"{hit['Grad-CAM 7x7']:.1f}% → {hit['Layer-CAM 14x14']:.1f}%",
                f"Occlusion 16 px gives the best Dice, {dice['Occlusion 16 px, stride 8']:.3f}, "
                f"but costs about 30x the time of a CAM",
                "32 px patches are too coarse for lesions this small",
                "Under 50 px no method localises reliably"],
            7.35, 4.6, 5.75, 2.7, 12)

    # ---------------------------------------------------------------- 9 single-sequence ablation + questions
    s = prs.slides.add_slide(blank)
    title(s, "9. Single-sequence ablation" + (" & open questions" if questions else ""),
          "ResNet-18, one MR sequence as input")
    df = pd.DataFrame([{"Input": lab, "AUC": f3(ex.loc[k, "auc"]), "PR-AUC": f3(ex.loc[k, "pr_auc"]),
                        "F1": f3(ex.loc[k, "f1"]), "Specificity": pct(ex.loc[k, "specificity"]),
                        "Bal. Acc.": pct(ex.loc[k, "balanced_acc"]), "MCC": f3(ex.loc[k, "mcc"]),
                        "Sens. <50px": pct(ex.loc[k, "sens_tiny"])}
                       for lab, k in [("FLAIR only", "FLAIR only"), ("T1gd only", "T1gd only"),
                                      ("T2w only", "T2w only"), ("FLAIR+T1gd+T2w", "ResNet-18")]])
    table(s, df, 0.5, 1.6, 9.0, 2.0, 13)
    bullets(s, ["FLAIR alone is close to the 3-channel input", "T1gd alone is the weakest sequence"],
            9.8, 1.6, 3.2, 2.2, 13)
    if questions:
        bullets(s, ["Open questions for the supervisor:", *questions], 0.5, 4.1, 12.3, 3.0, 14)
    return prs


def main():
    build().save(OUT / "progress_update_v2.pptx")
    print("saved", OUT / "progress_update_v2.pptx")


if __name__ == "__main__":
    main()
