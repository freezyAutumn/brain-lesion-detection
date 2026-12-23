r"""Final deck: slides 1-9 of v2 + MS3SEG (phase 4) + qualitative zoom-ins (phase 5).

Output: report\final_presentation.pptx   (earlier decks are left untouched)
Run:    python src/make_report_final.py
"""
import json

import nibabel as nib
import pandas as pd
from pptx.util import Inches

import config as C
from make_report import OUT, bullets, pct, table, title
from make_report_v2 import build, f3

R = C.PROJECT_DIR / "results"
D = C.PROJECT_DIR / "data" / "ms3seg"

QUESTIONS = ["Keep the 25% filter as the main BraTS setting, or switch to 10%?",
             "MS3SEG: add skull stripping, or keep the head mask?",
             "MS3SEG: train only on slices from the lesion-bearing range to remove the slice-position shortcut?",
             "Report patient-level detection as well as slice-level?"]


def build_final():
    """All 15 slides; returns the Presentation (reused by the short deck's appendix)."""
    prs = build(questions=None)   # open questions move to the last slide
    blank = prs.slide_layouts[6]
    ex = pd.read_csv(R / "metrics_extra.csv").set_index("model")
    posb = pd.read_csv(R / "position_baseline.csv").set_index("dataset")
    meta = pd.read_csv(D / "metadata.csv", dtype={"patient_id": str})
    split = pd.read_csv(D / "splits.csv", dtype={"patient_id": str})
    allm = pd.read_csv(D / "metadata_all.csv", dtype={"patient_id": str})
    cases = {(c["dataset"], c["case"]): c for c in json.load(open(R / "qualitative_cases.json"))}

    # ---------------------------------------------------------------- 10 MS3SEG data
    s = prs.slides.add_slide(blank)
    title(s, "10. Second dataset: MS3SEG, multiple sclerosis",
          "100 patients, FLAIR + T1 + T2, 256x256, 18-20 axial slices of ~7 mm")
    t = meta.groupby(["split", "label"]).size().unstack().reindex(["train", "val", "test"])
    pts = meta.groupby("split").patient_id.nunique()
    df = pd.DataFrame({"Split": ["Train", "Val", "Test", "Total"],
                       "Patients": [*(split.split.value_counts()[k] for k in ("train", "val", "test")), len(split)],
                       "Slices": [*(t.sum(axis=1).astype(int)), int(t.values.sum())],
                       "Lesion": [*t[1].astype(int), int(t[1].sum())],
                       "No lesion": [*t[0].astype(int), int(t[0].sum())]})
    table(s, df, 0.5, 1.6, 6.0, 2.0, 13)
    pos = meta[meta.label == 1].lesion_area
    size = pd.DataFrame({"Lesion area per slice": ["< 50 px", "50-199 px", "200-999 px", "≥ 1000 px", "median"],
                         "Positive slices": [int((pos < 50).sum()), int(((pos >= 50) & (pos < 200)).sum()),
                                             int(((pos >= 200) & (pos < 1000)).sum()), int((pos >= 1000).sum()),
                                             f"{int(pos.median())} px"]})
    table(s, size, 0.5, 4.0, 6.0, 2.2, 13)
    # true number of axial slices, read from the NIfTI headers
    n_axial = sum(nib.load(C.MS_IMAGES / p / f"{p}_FLAIR.nii.gz").shape[2] for p in split.patient_id)
    bullets(s, ["Same pipeline as BraTS: z-score, axial slices, 25% area filter, resize or tight crop, 70/15/15 by patient",
                "Volumes are not skull-stripped: a head mask from Otsu thresholding on FLAIR replaces the brain mask",
                "Target = abnormal WMH mask; normal WMH and ventricle masks are not lesions",
                "No contrast-enhanced T1: channels are FLAIR, T1, T2",
                f"{len(meta):,} of {n_axial:,} axial slices kept; {pct(t[1].sum() / t.values.sum())} positive",
                f"{pct((pos < 200).mean())} of positive slices have under 200 lesion pixels"],
            6.9, 1.6, 6.1, 5.5, 13)

    # ---------------------------------------------------------------- 11 MS3SEG detection
    s = prs.slides.add_slide(blank)
    title(s, "11. MS3SEG lesion detection", "Same training recipe as BraTS; threshold chosen on validation by best F1")
    rows = []
    for lab, k in [("DenseNet-121", "MS DenseNet-121"), ("ResNet-18", "MS ResNet-18"),
                   ("DenseNet-121 tight crop", "MS DenseNet-121 crop")]:
        r = ex.loc[k]
        rows.append({"Model": lab, "AUC": f3(r.auc), "PR-AUC": f3(r.pr_auc), "Sensitivity": pct(r.sensitivity),
                     "Specificity": pct(r.specificity), "Bal. Acc.": pct(r.balanced_acc), "MCC": f3(r.mcc),
                     "Sens. <50px": pct(r.sens_tiny)})
    rows.append({"Model": "Slice position only", "AUC": f3(posb.loc["MS3SEG", "auc_position_only"]),
                 "PR-AUC": "", "Sensitivity": "", "Specificity": "", "Bal. Acc.": "", "MCC": "", "Sens. <50px": ""})
    table(s, pd.DataFrame(rows), 0.5, 1.6, 12.3, 2.4, 13)
    dn = ex.loc["MS DenseNet-121"]
    bullets(s, [f"A model that sees only the slice position and head area reaches AUC "
                f"{f3(posb.loc['MS3SEG', 'auc_position_only'])}, as high as DenseNet-121 at {f3(dn.auc)}",
                f"On BraTS the same control reaches only {f3(posb.loc['BraTS', 'auc_position_only'])}",
                "On MS3SEG the CNN can score well from slice position alone, without seeing the lesions",
                f"Test set: {int(dn.n_slices)} slices from {int(pts['test'])} patients"],
            0.5, 4.4, 12.3, 2.8, 14)

    # ---------------------------------------------------------------- 12 MS3SEG localisation
    s = prs.slides.add_slide(blank)
    title(s, "12. MS3SEG localisation: resize vs tight crop, 7x7 vs 14x14",
          "DenseNet-121, test slices with a lesion")
    rows = []
    for vlab, v in (("Resize", "ms"), ("Tight crop", "ms_crop")):
        sm = pd.read_csv(R / v / "xai_regions_summary_densenet121.csv")
        for cfg, clab in (("Grad-CAM@L4", "Grad-CAM 7x7"), ("Layer-CAM@DB3", "Layer-CAM 14x14"),
                          ("Layer-CAM@DB3+L4", "Layer-CAM 14x14 + 7x7")):
            g = sm[sm.config == cfg].set_index("subset")
            rows.append({"Input": vlab, "Map": clab, "Hit all": pct(g.loc["all", "hit"]),
                         "Hit <200px": pct(g.loc["<200px", "hit"]), "Hit <50px": pct(g.loc["<50px", "hit"]),
                         "Energy all": pct(g.loc["all", "energy"]), "Dice all": f3(g.loc["all", "dice"]),
                         "Dice <200px": f3(g.loc["<200px", "dice"])})
    table(s, pd.DataFrame(rows), 0.4, 1.5, 12.5, 3.3, 12)
    te = meta[(meta.split == "test") & (meta.label == 1)]
    chance = (te.lesion_area / (te.brain_frac * 256 * 256)).mean()
    n = pd.read_csv(R / "ms" / "xai_regions_summary_densenet121.csv").drop_duplicates("subset").set_index("subset")
    st = pd.read_csv(R / "ms" / "cam_energy_by_structure.csv").set_index("structure")
    bullets(s, [f"Chance energy, lesion area over head area: {pct(chance)}",
                "Tight crop + 14x14 Layer-CAM gives the best hit and Dice: same direction as on BraTS",
                f"Absolute localisation stays very low: Grad-CAM puts {pct(st.loc['lesion', 'energy_share'])} of its heat "
                f"on lesions and {pct(st.loc['ventricle', 'energy_share'])} on ventricles, "
                f"{st.loc['lesion', 'ratio']:.1f}x and {st.loc['ventricle', 'ratio']:.1f}x their area share",
                f"Slices: {int(n.loc['all', 'n_slices'])} with a lesion, {int(n.loc['<200px', 'n_slices'])} under 200 px, "
                f"{int(n.loc['<50px', 'n_slices'])} under 50 px, {int(n.loc['all', 'n_patients'])} patients"],
            0.5, 5.0, 12.3, 2.3, 13)

    # ---------------------------------------------------------------- 13 qualitative BraTS
    q = lambda d, c: cases[(d, c)]
    s = prs.slides.add_slide(blank)
    title(s, "13. Qualitative: BraTS heat-maps vs manual segmentation")
    s.shapes.add_picture(str(R / "figures" / "qualitative_brats.png"), Inches(0.3), Inches(1.0), height=Inches(5.0))
    big, mid, tiny = q("brats", "Large tumour"), q("brats", "Tumour across the midline"), q("brats", "Lesion < 50 px")
    bullets(s, [f"Large tumours: the hot region is about the size of the mask, {big['ratio_gc7']:.1f}x, "
                "and centred on the oedema and core",
                f"Across the midline: Layer-CAM 14x14 picks only the tumour edge, {mid['ratio_lc14']:.1f}x the mask",
                f"Under 50 px: Grad-CAM 7x7 peaks at the brain edge; Layer-CAM 14x14 hits, "
                f"but its hot region is {tiny['ratio_lc14']:.0f}x the lesion: boundaries are over-extended",
                "One 7x7 cell covers 32x32 px, one 14x14 cell 16x16 px: neither can follow a lesion a few pixels wide"],
            8.3, 1.1, 4.8, 6.0, 12)

    # ---------------------------------------------------------------- 14 qualitative MS3SEG
    s = prs.slides.add_slide(blank)
    title(s, "14. Qualitative: MS3SEG heat-maps vs manual segmentation")
    s.shapes.add_picture(str(R / "figures" / "qualitative_ms3seg.png"), Inches(0.3), Inches(1.0), height=Inches(6.3))
    multi = next(c for (d, k), c in cases.items() if d == "ms3seg" and "separate" in k)
    hit = q("ms3seg", "Layer-CAM 14x14 hit")
    tiny = q("ms3seg", "Lesion < 50 px")
    bullets(s, [f"{multi['n_comp_gc7']} periventricular lesions on one slice: the peak lands on the ventricle "
                "between them and misses every lesion",
                f"Layer-CAM 14x14 can hit, but the hot region is {hit['ratio_lc14']:.0f}x the lesion and "
                f"reaches {hit['touched_lc14']} of {hit['n_comp_lc14']} lesions: satellite lesions are missed",
                f"Under 50 px: all maps peak near the posterior ventricles, even when the slice is classified positive, "
                f"p = {tiny['prob']:.2f}",
                "The maps are diffuse and favour lesions no more than ventricles or normal WMH, "
                "which matches the slice-position result"],
            7.9, 1.1, 5.2, 6.2, 12)

    # ---------------------------------------------------------------- 15 open questions
    s = prs.slides.add_slide(blank)
    title(s, "15. Open questions for the supervisor")
    bullets(s, QUESTIONS, 0.5, 1.5, 12.3, 4.0, 18)
    return prs


def main():
    prs = build_final()
    prs.save(OUT / "final_presentation.pptx")
    print("saved", OUT / "final_presentation.pptx")


if __name__ == "__main__":
    main()
