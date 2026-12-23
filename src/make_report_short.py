r"""Short deck for the oral presentation: 8 main slides + 6 appendix slides for questions.

Main slides are new, condensed versions of the full deck; the appendix slides are taken
unchanged from final_presentation.pptx and renumbered A1-A6.

Output: report\presentation_short.pptx   (earlier decks are left untouched)
Run:    python src/make_report_short.py
"""
import json
import re

import cv2
import pandas as pd
from pptx.util import Inches

import config as C
from make_report import OUT, bullets, pct, table, title
from make_report_final import build_final
from make_report_v2 import f3

R = C.PROJECT_DIR / "results"
DATA = C.PROJECT_DIR / "data"
ST = R / "stats"
FIG = R / "figures"
# full-deck slide number -> appendix label
APPENDIX = {4: "A1", 6: "A2", 8: "A3", 12: "A4", 13: "A5", 14: "A6"}


def drop_and_relabel(prs, offset):
    """Full-deck slides sit after the first `offset` slides: keep the appendix ones, renumber them."""
    ids = prs.slides._sldIdLst
    full = list(ids)[offset:]
    for n, sld in reversed(list(enumerate(full, 1))):
        if n not in APPENDIX:
            prs.part.drop_rel(sld.rId)
            ids.remove(sld)
    for n, slide in zip(sorted(APPENDIX), list(prs.slides)[offset:]):
        run = slide.shapes[0].text_frame.paragraphs[0].runs[0]
        run.text = re.sub(r"^\d+\.", APPENDIX[n] + ".", run.text)


def widths(tb, w):
    for j, x in enumerate(w):
        tb.columns[j].width = Inches(x)


def OCC_NOTES(o):
    sq, ci, c4, cm = "Square 16, s8, fill 0", "Circle r8, s8, fill 0", "Circle r8, s4, fill 0", "Circle r8, s4, fill mean"
    h = lambda run, cfg, sub="<200px": pct(o(run, cfg, sub, "hit"))
    tiny = max(o(r, c, "<50px", "hit") for r in ("densenet121", "convnext_tiny") for c in (sq, ci, c4, cm))
    return [f"Circle instead of square: hit under 200 px DenseNet-121 {h('densenet121', sq)} → {h('densenet121', ci)}, "
            f"ConvNeXt-Tiny {h('convnext_tiny', sq)} → {h('convnext_tiny', ci)}",
            f"Stride 4 adds a few points, {h('densenet121', c4)} and {h('convnext_tiny', c4)}, for 4x the time; "
            "mean fill ≈ zero fill",
            f"Under 50 px every setting hits ≤ {pct(tiny)}"]


def LAYER_NOTES(g, cx, dn, vt):
    v = lambda d, c, reg="WT", sub="all", col="hit": g(d, c, reg, sub, col)
    return [f"ConvNeXt-Tiny 28x28: hit {pct(v(cx, 'Layer-CAM@S1'))} vs {pct(v(cx, 'Layer-CAM@L4'))} at 7x7, "
            f"but Dice {f3(v(cx, 'Layer-CAM@S1', col='dice'))}: the peak lands in the tumour, the hot region is scattered",
            f"ViT rollout: best whole-tumour hit, {pct(v(vt, 'Rollout@14x14'))}, "
            f"but {pct(v(vt, 'Rollout@14x14', sub='<200px'))} under 200 px and "
            f"{pct(v(vt, 'Rollout@14x14', sub='<50px'))} under 50 px"]


def picture(s, path, x, y, max_w, max_h):
    """Largest size that fits the box, centred horizontally in it."""
    h, w = cv2.imread(str(path)).shape[:2]
    scale = min(max_w / w, max_h / h)
    s.shapes.add_picture(str(path), Inches(x + (max_w - w * scale) / 2), Inches(y), width=Inches(w * scale))
    return y + h * scale


def phase6_slides(prs):
    """A7-A11: occlusion ablation, ConvNeXt mid layers + ViT attention, size curve, statistical tests."""
    blank = prs.slide_layouts[6]
    occ = pd.read_csv(R / "occlusion_ablation_summary.csv")
    names = {"densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny"}
    o = lambda run, cfg, sub, col: float(occ[(occ.run == run) & (occ.config == cfg) & (occ.subset == sub)][col].iloc[0])

    # ---------------------------------------------------------------- A7 occlusion ablation
    s = prs.slides.add_slide(blank)
    title(s, "A7. Occlusion: patch shape, stride and fill value",
          "BraTS test slices with a whole-tumour lesion < 200 px; 16 px patch")
    rows = [{"Model": names[run], "Setting": cfg, "Hit <200px": pct(o(run, cfg, "<200px", "hit")),
             "Dice <200px": f3(o(run, cfg, "<200px", "dice")), "Saliency AUC": f3(o(run, cfg, "<200px", "sal_auc")),
             "Centroid dist.": f"{o(run, cfg, '<200px', 'dist'):.0f} px", "Hit <50px": pct(o(run, cfg, "<50px", "hit")),
             "ms / slice": f"{o(run, cfg, '<200px', 'ms_per_slice'):.0f}"}
            for run in names for cfg in occ.config.unique()]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 4.0, 13), [1.8, 2.9, 1.2, 1.2, 1.3, 1.4, 1.2, 1.5])
    n200 = int(occ[(occ.subset == "<200px")].n_slices.iloc[0]); n50 = int(occ[(occ.subset == "<50px")].n_slices.iloc[0])
    bullets(s, OCC_NOTES(o) + [f"{n200} slices under 200 px, {n50} under 50 px; map = mean probability drop per pixel"],
            0.5, 5.7, 12.3, 1.7, 14)

    # ---------------------------------------------------------------- A8 occlusion figure
    s = prs.slides.add_slide(blank)
    title(s, "A8. Occlusion settings on three lesion sizes", "DenseNet-121; last column zooms 2x on the lesion")
    picture(s, FIG / "fig2_occlusion.png", 0.3, 1.2, 12.7, 6.2)

    # ---------------------------------------------------------------- A9 ConvNeXt layers + ViT
    s = prs.slides.add_slide(blank)
    title(s, "A9. Deeper vs shallower layers, and ViT attention",
          "BraTS test slices with a tumour; ViT-Tiny trained with the same data and split")
    cx = pd.read_csv(R / "xai_regions_summary_convnext_tiny.csv")
    dn = pd.read_csv(R / "xai_regions_summary_densenet121.csv")
    vt = pd.read_csv(R / "xai_regions_summary_vit_tiny.csv")
    g = lambda d, cfg, reg, sub, col: float(d[(d.config == cfg) & (d.region == reg) & (d.subset == sub)][col].iloc[0])
    maps = [("ConvNeXt-Tiny", "Grad-CAM 7x7", cx, "Grad-CAM@L4"), ("ConvNeXt-Tiny", "Layer-CAM 7x7", cx, "Layer-CAM@L4"),
            ("ConvNeXt-Tiny", "Layer-CAM 14x14", cx, "Layer-CAM@S2"), ("ConvNeXt-Tiny", "Layer-CAM 28x28", cx, "Layer-CAM@S1"),
            ("DenseNet-121", "Layer-CAM 14x14", dn, "Layer-CAM@DB3"), ("ViT-Tiny", "Attention rollout 14x14", vt, "Rollout@14x14")]
    rows = [{"Model": m, "Map": lab, "Hit WT": pct(g(d, c, "WT", "all", "hit")), "Hit TC": pct(g(d, c, "TC", "all", "hit")),
             "Hit ET": pct(g(d, c, "ET", "all", "hit")), "Dice WT": f3(g(d, c, "WT", "all", "dice")),
             "Energy WT": pct(g(d, c, "WT", "all", "energy")), "Hit WT <200px": pct(g(d, c, "WT", "<200px", "hit")),
             "Hit WT <50px": pct(g(d, c, "WT", "<50px", "hit"))} for m, lab, d, c in maps]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 3.3, 13), [1.8, 2.6, 1.0, 1.0, 1.0, 1.0, 1.1, 1.5, 1.5])
    dci = pd.read_csv(ST / "detection_ci.csv").set_index("model")
    bullets(s, LAYER_NOTES(g, cx, dn, vt) +
            [f"ViT-Tiny detection: AUC {dci.loc['ViT-Tiny', 'auc']:.3f} "
             f"[{dci.loc['ViT-Tiny', 'auc_lo']:.3f}, {dci.loc['ViT-Tiny', 'auc_hi']:.3f}]"],
            0.5, 5.1, 12.3, 2.3, 14)

    # ---------------------------------------------------------------- A10 architecture figure
    s = prs.slides.add_slide(blank)
    title(s, "A10. Same slices, four explanation methods", "White = whole tumour; green x = peak inside, red x = outside")
    picture(s, FIG / "fig3_architectures.png", 0.3, 1.2, 12.7, 6.2)

    # ---------------------------------------------------------------- A11 size curve + tests
    s = prs.slides.add_slide(blank)
    title(s, "A11. Effect of lesion size, and statistical tests", "BraTS test set; 95% CI and tests resample patients")
    y = picture(s, FIG / "fig4_size_curve.png", 0.3, 1.15, 12.7, 3.3)
    t = pd.read_csv(ST / "tests.csv")
    pick = [("DeLong AUC", "ConvNeXt-Tiny", "DenseNet-121", "all", "AUC ConvNeXt-Tiny vs DenseNet-121"),
            ("DeLong AUC", "DenseNet-121", "ResNet-18", "all", "AUC DenseNet-121 vs ResNet-18"),
            ("McNemar hit", "BraTS tight crop vs resize, Grad-CAM 7x7", None, "all", "Hit: tight crop vs resize"),
            ("McNemar hit", "BraTS Layer-CAM 14x14 vs Grad-CAM 7x7", None, "all", "Hit: Layer-CAM 14x14 vs Grad-CAM 7x7"),
            ("McNemar hit", "BraTS Layer-CAM 14x14 vs Grad-CAM 7x7", None, "<200px", "Hit <200px: Layer-CAM 14x14 vs Grad-CAM 7x7"),
            ("McNemar hit", "BraTS Layer-CAM 14x14 vs Grad-CAM 7x7", None, "<50px", "Hit <50px: Layer-CAM 14x14 vs Grad-CAM 7x7")]
    rows = []
    for test, a, b, sub, lab in pick:
        r = t[(t.test == test) & (t.subset == sub) & ((t.a == a) & (t.b == b) if b else (t.comparison == a))].iloc[0]
        fmt = f3 if test.startswith("DeLong") else pct
        rows.append({"Comparison": lab, "Test": test.split()[0], "Slices": f"{int(r.n):,}",
                     "Before → after": f"{fmt(r.value_b)} → {fmt(r.value_a)}" if test.startswith("DeLong")
                     else f"{fmt(r.value_a)} → {fmt(r.value_b)}", "p": "< 0.001" if r.p < 0.001 else f"{r.p:.3f}"})
    widths(table(s, pd.DataFrame(rows), 0.4, y + 0.15, 12.5, 2.4, 12), [5.3, 1.4, 1.2, 3.0, 1.6])


def a2_figure(prs):
    """Appendix A2: the 9-column table is replaced by the grouped bar chart (figure 1)."""
    s = next(sl for sl in prs.slides if sl.shapes[0].text_frame.text.startswith("A2."))
    for shp in list(s.shapes)[1:]:
        shp._element.getparent().remove(shp._element)
    y = picture(s, FIG / "fig1_subregion_bars.png", 0.4, 1.3, 12.5, 4.8)
    ci = pd.read_csv(ST / "localisation_ci.csv")
    d = ci[(ci.model == "DenseNet-121") & (ci.subset == "all") & (ci.config == "Grad-CAM@L4")].set_index("region")
    bullets(s, ["Every model: hit falls from whole tumour to core to enhancing tumour; the heat follows the oedema",
                f"Slices: WT {int(d.loc['WT', 'n_slices']):,}, TC {int(d.loc['TC', 'n_slices']):,}, "
                f"ET {int(d.loc['ET', 'n_slices']):,} from {int(d.loc['WT', 'n_patients'])} test patients"],
            0.5, y + 0.1, 12.3, 1.2, 15)


def main():
    prs = build_final()
    blank = prs.slide_layouts[6]
    # new slides are added BEFORE the full-deck slides are dropped, so their part names
    # (slideN.xml) never collide with the slides kept for the appendix
    n_full = len(prs.slides)

    ex = pd.read_csv(R / "metrics_extra.csv").set_index("model")
    posb = pd.read_csv(R / "position_baseline.csv").set_index("dataset")
    bm = pd.read_csv(DATA / "metadata.csv")
    mm = pd.read_csv(DATA / "ms3seg" / "metadata.csv", dtype={"patient_id": str})
    bs = pd.read_csv(DATA / "splits.csv").split.value_counts()
    ms = pd.read_csv(DATA / "ms3seg" / "splits.csv", dtype={"patient_id": str}).split.value_counts()
    xai = pd.read_csv(R / "xai_summary.csv").set_index("run")
    reg = pd.read_csv(R / "xai_regions_summary_densenet121.csv")
    reg_crop = pd.read_csv(R / "crop" / "xai_regions_summary_densenet121.csv")
    thr = pd.read_csv(R / "threshold_tradeoff_densenet121.csv")
    st = pd.read_csv(R / "ms" / "cam_energy_by_structure.csv").set_index("structure")
    cases = {(c["dataset"], c["case"]): c for c in json.load(open(R / "qualitative_cases.json"))}
    g = lambda d, cfg, regn, sub="all", col="hit": float(d[(d.config == cfg) & (d.region == regn) & (d.subset == sub)][col].iloc[0])
    dci = pd.read_csv(ST / "detection_ci.csv").set_index("model")
    sp = pd.read_csv(ST / "spearman.csv")
    auc_ci = lambda m: f"{dci.loc[m, 'auc']:.3f} [{dci.loc[m, 'auc_lo']:.3f}, {dci.loc[m, 'auc_hi']:.3f}]"

    # ---------------------------------------------------------------- 1 task and data
    s = prs.slides.add_slide(blank)
    title(s, "Detecting brain lesions on MRI and explaining the decision",
          "Slice-level classifier + saliency maps, no segmentation training")
    df = pd.DataFrame([
        ["BraTS, MSD Task01", "Glioma", f"{bs.sum()}", "FLAIR, T1gd, T2w", f"{len(bm):,}",
         pct(bm.label.mean()), f"{int(bm[bm.label == 1].lesion_area.median()):,} px"],
        ["MS3SEG", "Multiple sclerosis", f"{ms.sum()}", "FLAIR, T1, T2", f"{len(mm):,}",
         pct(mm.label.mean()), f"{int(mm[mm.label == 1].lesion_area.median())} px"],
    ], columns=["Dataset", "Disease", "Patients", "Sequences", "2D slices", "With lesion", "Median lesion"])
    widths(table(s, df, 0.5, 1.7, 12.3, 1.3, 14), [2.3, 2.0, 1.2, 2.2, 1.4, 1.5, 1.7])
    bullets(s, ["Task 1: does the slice contain a lesion? ResNet-18, DenseNet-121, ConvNeXt-Tiny",
                "Task 2: do Grad-CAM, Grad-CAM++ and Layer-CAM point at the lesion drawn by the radiologist?",
                "70/15/15 split by patient: test patients are never seen in training",
                "Same pipeline and training recipe on both datasets"],
            0.5, 3.4, 12.3, 3.5, 17)

    # ---------------------------------------------------------------- 2 preprocessing
    s = prs.slides.add_slide(blank)
    title(s, "Preprocessing", "Same 6 steps on both datasets; tight crop as a variant before step 5")
    bp = int(bm.label.sum()); mp = int(mm.label.sum())
    df = pd.DataFrame([
        ["1", "Sequence selection, 3 channels", "FLAIR + T1gd + T2w", "FLAIR + T1 + T2"],
        ["2", "Z-score per patient and sequence", "inside the brain mask", "inside a head mask, not skull-stripped"],
        ["3", "Axial slices, keep brain area ≥ 25%", f"75,020 → {len(bm):,} slices, {bm.patient_id.nunique()} patients",
         f"1,985 → {len(mm):,} slices, {mm.patient_id.nunique()} patients"],
        ["4", "Label 1 if any lesion pixel", f"whole tumour: {bp:,} pos / {len(bm) - bp:,} neg",
         f"MS lesion mask: {mp:,} pos / {len(mm) - mp:,} neg"],
        ["5", "Resize to 224x224", "240 → 224, images bilinear, masks nearest", "256 → 224, same"],
        ["6", "Split by patient, 70/15/15, seed 42", " / ".join(str(bs[k]) for k in ("train", "val", "test")) + " patients",
         " / ".join(str(ms[k]) for k in ("train", "val", "test")) + " patients"],
    ], columns=["", "Step", "BraTS", "MS3SEG"])
    widths(table(s, df, 0.5, 1.6, 12.3, 4.4, 14), [0.5, 4.0, 3.9, 3.9])

    # ---------------------------------------------------------------- 3 BraTS detection
    s = prs.slides.add_slide(blank)
    title(s, "BraTS: detection works, except on tiny lesions", "Test set, threshold chosen on validation by best F1")
    rows = [{"Model": m, "AUC (95% CI)": auc_ci(m), "PR-AUC": f3(ex.loc[m, "pr_auc"]),
             "Precision": pct(ex.loc[m, "precision"]), "F1": f3(ex.loc[m, "f1"]),
             "Specificity": pct(ex.loc[m, "specificity"]), "Bal. Acc.": pct(ex.loc[m, "balanced_acc"]),
             "MCC": f3(ex.loc[m, "mcc"]), "Sens. <50px": pct(ex.loc[m, "sens_tiny"]),
             "Sens. 1k-5k px": pct(ex.loc[m, "sens_regular"])}
            for m in ("ResNet-18", "DenseNet-121", "ConvNeXt-Tiny")]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 1.7, 13), [1.9, 2.0] + [1.075] * 8)
    s.shapes.add_picture(str(OUT / "size_curve.png"), Inches(0.5), Inches(3.45), width=Inches(6.6))
    b, lo = thr.iloc[0], thr.iloc[-1]
    tiny = ex.loc[["ResNet-18", "DenseNet-121", "ConvNeXt-Tiny"], "sens_tiny"]
    bullets(s, ["All three models reach AUC ≥ 0.96",
                f"Lesions above 500 px: ~100% detected; under 50 px: {pct(tiny.min())} to {pct(tiny.max())}",
                f"Lowering the threshold to 0.20 lifts tiny-lesion recall {pct(b.sens_tiny)} → {pct(lo.sens_tiny)}, "
                f"but specificity drops {pct(b.specificity)} → {pct(lo.specificity)}"],
            7.4, 3.6, 5.5, 3.6, 15)

    # ---------------------------------------------------------------- 4 BraTS localisation
    s = prs.slides.add_slide(blank)
    title(s, "BraTS: where do the heat-maps point?", "DenseNet-121, all test slices with a tumour; hit = peak inside the mask")
    maps = [("Grad-CAM@L4", "Grad-CAM 7x7"), ("Grad-CAM++@L4", "Grad-CAM++ 7x7"), ("Layer-CAM@L4", "Layer-CAM 7x7"),
            ("Layer-CAM@DB3", "Layer-CAM 14x14"), ("Layer-CAM@DB3+L4", "Layer-CAM 14x14 + 7x7")]
    rows = [{"Map": lab, "Hit WT": pct(g(reg, c, "WT")), "Hit TC": pct(g(reg, c, "TC")), "Hit ET": pct(g(reg, c, "ET")),
             "Dice WT": f3(g(reg, c, "WT", col="dice")), "Hit WT <200px": pct(g(reg, c, "WT", "<200px"))}
            for c, lab in maps]
    table(s, pd.DataFrame(rows), 0.5, 1.6, 12.3, 2.6, 14)
    bullets(s, [f"Backbone matters more than the CAM variant: Grad-CAM hit ResNet-18 {pct(xai.loc['resnet18', 'Grad-CAM hit'])}, "
                f"DenseNet-121 {pct(xai.loc['densenet121', 'Grad-CAM hit'])}, ConvNeXt-Tiny {pct(xai.loc['convnext_tiny', 'Grad-CAM hit'])}",
                "The best classifier, ConvNeXt-Tiny, localises worst",
                "The heat follows the oedema: hit drops from whole tumour to core to enhancing tumour",
                f"14x14 Layer-CAM is the best map, but under 50 px every map hits "
                f"≤ {pct(max(g(reg, c, 'WT', '<50px') for c, _ in maps))}"],
            0.5, 4.5, 12.3, 2.8, 15)

    # ---------------------------------------------------------------- 5 what changes the results
    s = prs.slides.add_slide(blank)
    title(s, "BraTS: what changes the results", "DenseNet-121 for preprocessing, ResNet-18 for input sequences")
    pre = [("Baseline", "DenseNet-121", g(reg, "Grad-CAM@L4", "WT")),
           ("Tight crop", "DenseNet-121 crop", g(reg_crop, "Grad-CAM@L4", "WT")),
           ("10% brain filter", "DenseNet-121 10%", None),
           ("10% model on the 25% test", "DenseNet-121 10% on 25% test", None)]
    df = pd.DataFrame([{"Preprocessing": lab, "AUC": f3(ex.loc[k, "auc"]), "Specificity": pct(ex.loc[k, "specificity"]),
                        "Bal. Acc.": pct(ex.loc[k, "balanced_acc"]), "Sens. <50px": pct(ex.loc[k, "sens_tiny"]),
                        "Grad-CAM hit": pct(h) if h is not None else ""} for lab, k, h in pre])
    widths(table(s, df, 0.5, 1.6, 8.2, 2.2, 13), [2.6, 1.0, 1.2, 1.2, 1.2, 1.0])
    df = pd.DataFrame([{"Input": lab, "AUC": f3(ex.loc[k, "auc"]), "MCC": f3(ex.loc[k, "mcc"])}
                       for lab, k in (("FLAIR", "FLAIR only"), ("T1gd", "T1gd only"), ("T2w", "T2w only"),
                                      ("All three", "ResNet-18"))])
    table(s, df, 9.1, 1.6, 3.7, 2.2, 13)
    gb, gc = g(reg, "Grad-CAM@L4", "WT"), g(reg_crop, "Grad-CAM@L4", "WT")
    bullets(s, [f"Tight crop: same AUC, Grad-CAM hit +{100 * (gc - gb):.0f} points",
                f"10% filter: specificity {pct(ex.loc['DenseNet-121 10%', 'specificity'])} on its own test set, "
                f"{pct(ex.loc['DenseNet-121 10% on 25% test', 'specificity'])} on the 25% test slices: "
                "the gain comes from easier negative slices",
                "FLAIR alone is nearly as good as three sequences; T1gd alone is the weakest"],
            0.5, 4.2, 12.3, 3.0, 15)

    # ---------------------------------------------------------------- 6 MS3SEG
    s = prs.slides.add_slide(blank)
    title(s, "MS3SEG: high AUC, but not from the lesions", "Same pipeline on multiple sclerosis; median lesion 106 px")
    rows = [{"Model": lab, "AUC (95% CI)": auc_ci(k), "PR-AUC": f3(ex.loc[k, "pr_auc"]),
             "Precision": pct(ex.loc[k, "precision"]), "F1": f3(ex.loc[k, "f1"]),
             "Specificity": pct(ex.loc[k, "specificity"]), "Bal. Acc.": pct(ex.loc[k, "balanced_acc"]),
             "MCC": f3(ex.loc[k, "mcc"])}
            for lab, k in (("DenseNet-121", "MS DenseNet-121"), ("ResNet-18", "MS ResNet-18"),
                           ("DenseNet-121 tight crop", "MS DenseNet-121 crop"))]
    rows.append({"Model": "Slice position only, no image", "AUC (95% CI)": f3(posb.loc["MS3SEG", "auc_position_only"]),
                 **{k: "" for k in ("PR-AUC", "Precision", "F1", "Specificity", "Bal. Acc.", "MCC")}})
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 2.2, 13), [3.3, 2.0] + [1.2] * 6)
    msr = pd.read_csv(R / "ms" / "xai_regions_summary_densenet121.csv")
    msc = pd.read_csv(R / "ms_crop" / "xai_regions_summary_densenet121.csv")
    loc = [("Resize, Grad-CAM 7x7", msr, "Grad-CAM@L4"), ("Crop, Layer-CAM 14x14", msc, "Layer-CAM@DB3"),
           ("Crop, Layer-CAM 14x14 + 7x7", msc, "Layer-CAM@DB3+L4")]
    df = pd.DataFrame([{"Heat-map": lab, "Hit": pct(g(d, c, "Lesion")), "Dice": f3(g(d, c, "Lesion", col="dice"))}
                       for lab, d, c in loc])
    widths(table(s, df, 0.4, 4.1, 5.3, 1.6, 13), [3.1, 1.1, 1.1])
    rho = sp[(sp.model == "MS DenseNet-121") & (sp.y == "probability (no-lesion slices)")].iloc[0]
    bullets(s, [f"Slice position alone reaches AUC {f3(posb.loc['MS3SEG', 'auc_position_only'])}, "
                f"as high as the CNN; on BraTS only {f3(posb.loc['BraTS', 'auc_position_only'])}",
                f"On slices without lesion, the CNN probability rises with slice position: Spearman ρ = {rho.rho:.2f}",
                f"Heat-maps: {pct(st.loc['lesion', 'energy_share'])} of the heat on lesions, "
                f"{pct(st.loc['ventricle', 'energy_share'])} on ventricles"],
            6.0, 4.0, 6.9, 3.2, 14)

    # ---------------------------------------------------------------- 7 qualitative
    s = prs.slides.add_slide(blank)
    title(s, "Heat-maps vs manual segmentation")
    s.shapes.add_picture(str(R / "figures" / "qualitative_compact.png"), Inches(0.4), Inches(1.0), height=Inches(6.4))
    tb = cases[("brats", "Lesion < 50 px")]
    hit = cases[("ms3seg", "Layer-CAM 14x14 hit")]
    bullets(s, ["Large tumour: hot region about the size of the tumour",
                f"Tiny lesion: only 14x14 Layer-CAM hits, with a hot region {tb['ratio_lc14']:.0f}x the lesion",
                "Many MS lesions: the peak falls on the ventricle between them",
                f"Small MS lesions: {hit['touched_lc14']} of {hit['n_comp_lc14']} reached; the satellite lesion is missed",
                "One 7x7 cell covers 32x32 px: too coarse for lesions a few pixels wide"],
            6.8, 1.2, 6.3, 6.0, 15)

    # ---------------------------------------------------------------- 8 conclusions
    s = prs.slides.add_slide(blank)
    title(s, "Conclusions")
    bullets(s, ["Slice classification is reliable on BraTS, AUC ≥ 0.96, but tiny lesions are often missed",
                "Saliency maps find large tumours, not tiny or multiple lesions",
                "Higher spatial resolution helps localisation: tight crop and 14x14 Layer-CAM",
                "A high AUC does not prove the model sees the lesion: check with a no-image control"],
            0.5, 1.6, 12.3, 4.0, 20)

    # phase-6 appendix slides, also created before any slide is dropped
    ids = prs.slides._sldIdLst
    n_before = len(ids)
    phase6_slides(prs)
    new_els = list(ids)[n_before:]

    # move the full-deck slides behind the new ones, keep only the appendix slides,
    # then put the phase-6 slides last (A7...)
    for el in list(ids)[:n_full]:
        ids.remove(el); ids.append(el)
    drop_and_relabel(prs, offset=len(prs.slides) - n_full)
    for el in new_els:
        ids.remove(el); ids.append(el)
    a2_figure(prs)

    prs.save(OUT / "presentation_short.pptx")
    print("saved", OUT / "presentation_short.pptx", len(prs.slides), "slides")


if __name__ == "__main__":
    main()
