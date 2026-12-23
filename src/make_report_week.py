r"""Weekly update deck: one recap slide of last week, then only this week's new work (phase 6).

Output: report\weekly_update_20261210.pptx   (other decks are left untouched)
Run:    python src/make_report_week.py   (after run_phase6.ps1)
"""
import pandas as pd
from pptx import Presentation
from scipy.stats import binomtest
from pptx.util import Inches

import config as C
from make_report import OUT, bullets, pct, table, title
from make_report_short import picture, widths
from make_report_v2 import f3

R = C.PROJECT_DIR / "results"
ST = R / "stats"
FIG = R / "figures"
BRATS = ["ResNet-18", "DenseNet-121", "ConvNeXt-Tiny", "ViT-Tiny"]
# final order of the built slides: each figure follows the table it illustrates;
# slide 3 (size table) is dropped, its key line is on the detection slide
ORDER = [1, 2, 5, 4, 10, 6, 7, 8, 9, 11, 12]


def p_fmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def peq(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    dci = pd.read_csv(ST / "detection_ci.csv").set_index("model")
    dbs = pd.read_csv(ST / "detection_by_size.csv")
    tests = pd.read_csv(ST / "tests.csv")
    sp = pd.read_csv(ST / "spearman.csv")
    occ = pd.read_csv(R / "occlusion_ablation_summary.csv")
    auc_ci = lambda m: f"{dci.loc[m, 'auc']:.3f} [{dci.loc[m, 'auc_lo']:.3f}, {dci.loc[m, 'auc_hi']:.3f}]"
    d = lambda m, b="all": dbs[(dbs.model == m) & (dbs.bucket == b)].iloc[0]

    # ---------------------------------------------------------------- 1 recap + this week
    s = prs.slides.add_slide(blank)
    title(s, "Weekly update: statistics, occlusion ablation, attention maps",
          "Brain lesion detection on MRI, BraTS + MS3SEG")
    bullets(s, ["Last week",
                "Slice classifiers on BraTS: AUC ≥ 0.96, tiny lesions < 50 px often missed",
                "Grad-CAM finds large tumours; 14x14 Layer-CAM and tight crop localise better",
                "MS3SEG: AUC 0.95, but slice position alone reaches 0.947"],
            0.5, 1.6, 5.8, 4.5, 16)
    bullets(s, ["This week",
                "Full metrics with 95% patient-bootstrap CI, calibration, metrics by lesion size",
                "Paired tests: DeLong, McNemar, Wilcoxon; Spearman correlations",
                "Occlusion ablation: patch shape, stride, fill value",
                "ConvNeXt-Tiny Layer-CAM at 14x14 and 28x28",
                "ViT-Tiny trained on the same split, attention rollout",
                "New figures: sub-region bars, method comparison, size curves"],
            6.8, 1.6, 6.0, 5.5, 16)
    for tb in list(s.shapes)[1:]:
        tb.text_frame.paragraphs[0].runs[0].font.bold = True

    # ---------------------------------------------------------------- 2 detection with CI
    s = prs.slides.add_slide(blank)
    title(s, "Detection: all metrics with 95% CI", "BraTS test set, 70 patients; CI = 1,000 bootstrap resamples of patients")
    rows = [{"Model": m, "AUC (95% CI)": auc_ci(m), "PR-AUC": f3(d(m).pr_auc), "Precision": pct(d(m).precision),
             "Recall": pct(d(m).recall), "F1": f3(d(m).f1), "Bal. Acc.": pct(d(m).balanced_acc), "MCC": f3(d(m).mcc),
             "ECE": f3(d(m).ece), "Brier": f3(d(m).brier)} for m in BRATS]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 2.3, 13), [1.8, 2.3] + [1.05] * 8)
    dl = tests[tests.test == "DeLong AUC"].set_index(["a", "b"])
    pr = lambda a, b: p_fmt(dl.loc[(a, b), "p"])
    bullets(s, [f"DeLong: ConvNeXt-Tiny > DenseNet-121, p = {pr('ConvNeXt-Tiny', 'DenseNet-121')}; "
                f"DenseNet-121 > ResNet-18, p = {pr('DenseNet-121', 'ResNet-18')}",
                f"ViT-Tiny = DenseNet-121, p = {pr('ViT-Tiny', 'DenseNet-121')}: a transformer detects as well as the CNNs",
                "The CIs overlap: differences between models are small, about 0.01 AUC",
                f"Recall under 50 px only {pct(min(d(m, '<50px').recall for m in BRATS))} to "
                f"{pct(max(d(m, '<50px').recall for m in BRATS))}; above 200 px ≥ 99%",
                "ECE = calibration error, Brier = mean squared error of the probability; ConvNeXt-Tiny is best calibrated"],
            0.5, 4.2, 12.3, 3.0, 15)

    # ---------------------------------------------------------------- 3 detection by size
    s = prs.slides.add_slide(blank)
    title(s, "Detection by lesion size", "Each column: positives of that size + all negative slices")
    rows = []
    for m in BRATS:
        r = {"Model": m}
        for b in ("<50px", "50-200px", ">200px"):
            x = d(m, b)
            r[f"Recall {b}"] = pct(x.recall); r[f"F1 {b}"] = f3(x.f1); r[f"ECE {b}"] = f3(x.ece)
        rows.append(r)
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 2.4, 13), [1.7] + [1.2] * 9)
    n = {b: int(d("DenseNet-121", b).n_pos) for b in ("<50px", "50-200px", ">200px")}
    bullets(s, [f"Recall under 50 px: {pct(min(d(m, '<50px').recall for m in BRATS))} to "
                f"{pct(max(d(m, '<50px').recall for m in BRATS))}; above 200 px ≥ 99%",
                "Small lesions are also worse calibrated: ECE under 50 px is 3-5x the ECE above 200 px",
                "The best model overall, ConvNeXt-Tiny, has the lowest recall on tiny lesions",
                f"Positive slices: {n['<50px']} under 50 px, {n['50-200px']} at 50-200 px, {n['>200px']:,} above 200 px"],
            0.5, 4.3, 12.3, 3.0, 15)

    # ---------------------------------------------------------------- 4 sub-regions with CI
    s = prs.slides.add_slide(blank)
    title(s, "Localisation by tumour sub-region, with 95% CI", "Grad-CAM 7x7; same data as last week, now with CIs")
    y = picture(s, FIG / "fig1_subregion_bars.png", 0.4, 1.3, 12.5, 4.8)
    bullets(s, ["DenseNet-121 localises best on whole tumour and core; on the whole tumour its CI does not overlap ConvNeXt-Tiny",
                "Hit falls from whole tumour to core to enhancing tumour: the heat follows the oedema"],
            0.5, y + 0.1, 12.3, 1.2, 15)

    # ---------------------------------------------------------------- 5 paired tests
    s = prs.slides.add_slide(blank)
    title(s, "Are the localisation gains significant?", "DenseNet-121, BraTS whole tumour; paired on the same slices")
    pick = [("BraTS tight crop vs resize, Grad-CAM 7x7", "Tight crop vs resize"),
            ("BraTS Layer-CAM 14x14 vs Grad-CAM 7x7", "Layer-CAM 14x14 vs Grad-CAM 7x7")]
    rows = []
    for comp, lab in pick:
        for sub in ("all", "<200px", "<50px"):
            g = tests[(tests.comparison == comp) & (tests.subset == sub)].set_index("test")
            mc, wd = g.loc["McNemar hit"], g.loc["Wilcoxon Dice"]
            rows.append({"Comparison": lab, "Slices": f"{sub}, n = {int(mc.n):,}",
                         "Hit": f"{pct(mc.value_a)} → {pct(mc.value_b)}", "McNemar p": p_fmt(mc.p),
                         "Dice": f"{f3(wd.value_a)} → {f3(wd.value_b)}", "Wilcoxon p": p_fmt(wd.p)})
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 3.3, 13), [3.6, 2.2, 2.0, 1.4, 1.9, 1.4])
    rho = sp[(sp.model == "DenseNet-121") & (sp.config == "Grad-CAM@L4") & (sp.y == "dice")].iloc[0]
    bullets(s, ["All slices: both changes improve the hit significantly",
                "Under 200 px: Layer-CAM 14x14 doubles the hit; tight crop improves only the Dice",
                "Under 50 px: no significant hit gain, Dice stays around 0.01: nothing localises lesions that small",
                f"Spearman log(lesion area) vs Dice: ρ = {rho.rho:.2f}, the score is driven by lesion size"],
            0.5, 5.1, 12.3, 2.2, 15)

    # ---------------------------------------------------------------- 6 occlusion ablation
    s = prs.slides.add_slide(blank)
    title(s, "Occlusion ablation: shape, stride, fill value",
          "BraTS test slices with lesion < 200 px; 16 px patch; map = mean probability drop per pixel")
    names = {"densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny"}
    o = lambda run, cfg, sub, col: float(occ[(occ.run == run) & (occ.config == cfg) & (occ.subset == sub)][col].iloc[0])
    cfgs = list(occ.config.unique())
    rows = [{"Model": names[run], "Setting": cfg, "Hit <200px": pct(o(run, cfg, "<200px", "hit")),
             "Dice <200px": f3(o(run, cfg, "<200px", "dice")), "Saliency AUC": f3(o(run, cfg, "<200px", "sal_auc")),
             "Centroid dist.": f"{o(run, cfg, '<200px', 'dist'):.0f} px", "Hit <50px": pct(o(run, cfg, "<50px", "hit")),
             "ms / slice": f"{o(run, cfg, '<200px', 'ms_per_slice'):.0f}"} for run in names for cfg in cfgs]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 4.0, 13), [1.8, 2.9, 1.2, 1.2, 1.3, 1.4, 1.2, 1.5])
    sq, ci, c4 = cfgs[0], cfgs[1], cfgs[2]
    sw = {}   # paired square -> circle (stride 8) hit changes, exact McNemar
    for run in names:
        pv = pd.read_csv(R / f"occlusion_ablation_{run}.csv").pivot_table(index="row", columns="config", values="hit")
        gained, lost = int(((pv[sq] == 0) & (pv[ci] == 1)).sum()), int(((pv[sq] == 1) & (pv[ci] == 0)).sum())
        sw[run] = (gained, lost, binomtest(gained, gained + lost, 0.5).pvalue)
    h = lambda run, cfg: pct(o(run, cfg, "<200px", "hit"))
    bullets(s, [f"Circle instead of square nearly doubles the hit: DenseNet-121 {h('densenet121', sq)} → "
                f"{h('densenet121', ci)}, ConvNeXt-Tiny {h('convnext_tiny', sq)} → {h('convnext_tiny', ci)}",
                f"Stride 4 adds a few points, {h('densenet121', c4)} and {h('convnext_tiny', c4)}, for 4x the time; "
                "mean fill ≈ zero fill",
                f"Paired on the same slices, square → circle: DenseNet-121 {sw['densenet121'][0]} gained / "
                f"{sw['densenet121'][1]} lost, McNemar {peq(sw['densenet121'][2])}; ConvNeXt-Tiny "
                f"{sw['convnext_tiny'][0]} / {sw['convnext_tiny'][1]}, {peq(sw['convnext_tiny'][2])}",
                "Under 50 px every setting hits ≤ 6%"],
            0.5, 5.7, 12.3, 1.7, 14)

    # ---------------------------------------------------------------- 7 occlusion figure
    s = prs.slides.add_slide(blank)
    title(s, "Occlusion: square vs circle on small lesions",
          f"DenseNet-121; rows 1-2 are 2 of the {sw['densenet121'][0]} slices where the square misses and the circle hits "
          f"({sw['densenet121'][1]} go the other way); last column zooms 2x")
    picture(s, FIG / "fig2_occlusion.png", 0.3, 1.2, 12.7, 6.2)

    # ---------------------------------------------------------------- 8 layers + ViT
    s = prs.slides.add_slide(blank)
    title(s, "Shallower CAM layers and ViT attention", "BraTS test slices with a tumour; ViT-Tiny trained on the same split")
    cx = pd.read_csv(R / "xai_regions_summary_convnext_tiny.csv")
    dn = pd.read_csv(R / "xai_regions_summary_densenet121.csv")
    vt = pd.read_csv(R / "xai_regions_summary_vit_tiny.csv")
    g = lambda df, cfg, reg, sub, col: float(df[(df.config == cfg) & (df.region == reg) & (df.subset == sub)][col].iloc[0])
    maps = [("ConvNeXt-Tiny", "Layer-CAM 7x7", cx, "Layer-CAM@L4"), ("ConvNeXt-Tiny", "Layer-CAM 14x14", cx, "Layer-CAM@S2"),
            ("ConvNeXt-Tiny", "Layer-CAM 28x28", cx, "Layer-CAM@S1"), ("DenseNet-121", "Layer-CAM 14x14", dn, "Layer-CAM@DB3"),
            ("ViT-Tiny", "Attention rollout 14x14", vt, "Rollout@14x14")]
    rows = [{"Model": m, "Map": lab, "Hit WT": pct(g(df, c, "WT", "all", "hit")), "Hit TC": pct(g(df, c, "TC", "all", "hit")),
             "Hit ET": pct(g(df, c, "ET", "all", "hit")), "Dice WT": f3(g(df, c, "WT", "all", "dice")),
             "Energy WT": pct(g(df, c, "WT", "all", "energy")), "Hit WT <200px": pct(g(df, c, "WT", "<200px", "hit")),
             "Hit WT <50px": pct(g(df, c, "WT", "<50px", "hit"))} for m, lab, df, c in maps]
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 3.0, 13), [1.8, 2.6, 1.0, 1.0, 1.0, 1.0, 1.1, 1.5, 1.5])
    v = lambda df, c, sub="all", col="hit": g(df, c, "WT", sub, col)
    bullets(s, [f"ConvNeXt-Tiny 28x28: hit {pct(v(cx, 'Layer-CAM@S1'))} vs {pct(v(cx, 'Layer-CAM@L4'))} at 7x7, but Dice "
                f"{f3(v(cx, 'Layer-CAM@S1', col='dice'))}: the peak lands in the tumour, the hot region is scattered",
                "ConvNeXt-Tiny 14x14 is worse than both: shallower is not always better",
                f"ViT rollout: best whole-tumour hit, {pct(v(vt, 'Rollout@14x14'))}, but "
                f"{pct(v(vt, 'Rollout@14x14', '<200px'))} under 200 px and {pct(v(vt, 'Rollout@14x14', '<50px'))} under 50 px"],
            0.5, 4.8, 12.3, 2.5, 15)

    # ---------------------------------------------------------------- 9 method comparison figure
    s = prs.slides.add_slide(blank)
    title(s, "Same slices, four explanation methods", "White = whole tumour; green x = peak inside, red x = outside")
    picture(s, FIG / "fig3_architectures.png", 0.3, 1.2, 12.7, 6.2)

    # ---------------------------------------------------------------- 10 size curve
    s = prs.slides.add_slide(blank)
    title(s, "Everything degrades below ~100 px", "BraTS test set, lesion area on a log scale; dotted line = 50 px")
    y = picture(s, FIG / "fig4_size_curve.png", 0.3, 1.3, 12.7, 4.2)
    bullets(s, ["Detection holds up longer than localisation: sensitivity is still ~80% at 50-200 px, Grad-CAM hit under 20%",
                "Layer-CAM 14x14 and ViT rollout shift the hit curve left, i.e. work on smaller lesions than Grad-CAM 7x7",
                "Under 50 px all maps are near zero"],
            0.5, y + 0.2, 12.3, 1.8, 15)

    # ---------------------------------------------------------------- 11 MS3SEG shortcut
    s = prs.slides.add_slide(blank)
    title(s, "MS3SEG: new evidence for the slice-position shortcut",
          "Spearman correlation between relative slice position and the predicted probability")
    lab = {"MS DenseNet-121": "MS3SEG DenseNet-121", "MS ResNet-18": "MS3SEG ResNet-18",
           "MS DenseNet-121 crop": "MS3SEG DenseNet-121 crop", "DenseNet-121": "BraTS DenseNet-121"}
    rows = []
    for m, l in lab.items():
        z = sp[(sp.model == m) & (sp.x == "relative slice position")].set_index("y")
        auc = auc_ci(m)
        rows.append({"Model": l, "AUC (95% CI)": auc, "PR-AUC": f3(d(m).pr_auc), "Precision": pct(d(m).precision),
                     "F1": f3(d(m).f1), "MCC": f3(d(m).mcc),
                     "ρ no-lesion slices": f"{z.loc['probability (no-lesion slices)', 'rho']:.2f}",
                     "p": p_fmt(z.loc["probability (no-lesion slices)", "p"]),
                     "ρ lesion slices": f"{z.loc['probability (lesion slices)', 'rho']:.2f}",
                     "p ": p_fmt(z.loc["probability (lesion slices)", "p"])})
    widths(table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 2.4, 12),
           [2.6, 2.2, 0.85, 1.05, 0.8, 0.8, 1.2, 0.95, 1.1, 0.95])
    dl = tests[tests.test == "DeLong AUC"].set_index(["a", "b"])
    bullets(s, ["On MS3SEG, slices without any lesion get a higher probability the further they are along the slice index",
                "On BraTS there is no such trend, ρ ≈ 0",
                f"MS3SEG model differences are not significant: DenseNet-121 vs ResNet-18 p = "
                f"{p_fmt(dl.loc[('MS DenseNet-121', 'MS ResNet-18'), 'p'])}, tight crop vs resize p = "
                f"{p_fmt(dl.loc[('MS DenseNet-121 crop', 'MS DenseNet-121'), 'p'])}"],
            0.5, 4.3, 12.3, 3.0, 15)

    # ---------------------------------------------------------------- 12 summary
    s = prs.slides.add_slide(blank)
    title(s, "Summary of this week")
    bullets(s, ["Model differences in AUC are small but significant on BraTS; ViT-Tiny matches the CNNs",
                "Tight crop and 14x14 Layer-CAM improve localisation significantly on all slices; under 50 px neither helps",
                "Occlusion: a circular patch nearly doubles the small-lesion hit (paired McNemar p ≤ 0.004 for both models); "
                "stride and fill value matter little",
                "ViT attention rollout gives the best whole-tumour hit, but also fails on small lesions",
                "MS3SEG: the probability follows slice position even without lesions, confirming the shortcut"],
            0.5, 1.6, 12.3, 5.0, 19)

    ids = prs.slides._sldIdLst
    built = list(ids)
    for n, sld in enumerate(built, 1):
        if n not in ORDER:
            prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    for n in ORDER:
        ids.append(built[n - 1])

    out = OUT / "weekly_update_20261210.pptx"
    prs.save(out)
    print("saved", out, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
