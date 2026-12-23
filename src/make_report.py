r"""Step 5 - build the 4 progress slides (python-pptx) from the result files.

Run after the whole pipeline:  python src/make_report.py
Output: report\progress_update.pptx
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

import config as C

OUT = C.PROJECT_DIR / "report"
NAMES = {"resnet18": "ResNet-18", "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny",
         "resnet18_flair": "FLAIR only", "resnet18_t1gd": "T1gd only", "resnet18_t2w": "T2w only"}
BLUE, GREY = "#2f6db5", "#9aa5b1"


# ------------------------------------------------------------------ figures
def fig_split():
    meta = pd.read_csv(C.META_FILE)
    t = meta.groupby(["split", "label"]).size().unstack().reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(t.index, t[1], color=BLUE, label="lesion")
    ax.bar(t.index, t[0], bottom=t[1], color=GREY, label="no lesion")
    for i, s in enumerate(t.index):
        ax.text(i, t.loc[s].sum() * 1.01, f"{t.loc[s].sum():,}", ha="center", fontsize=10)
    ax.set_ylabel("2D slices"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / "split.png", dpi=160); plt.close(fig)
    return t


def fig_size_curve(ev):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for r, c in zip(ev, [BLUE, "#e07b39", "#3a9d5d"]):
        k = list(r["size_curve"])
        ax.plot(k, [r["size_curve"][b][1] for b in k], marker="o", color=c, label=NAMES[r["run"]])
    ax.set_ylabel("sensitivity"); ax.set_xlabel("lesion area in pixels")
    ax.set_ylim(0, 1.02); ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / "size_curve.png", dpi=160); plt.close(fig)


# ------------------------------------------------------------------ pptx helpers
def title(slide, text, sub=None):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8)).text_frame
    tb.text = text; tb.paragraphs[0].runs[0].font.size = Pt(28); tb.paragraphs[0].runs[0].font.bold = True
    tb.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x1f, 0x3b, 0x63)
    if sub:
        p = tb.add_paragraph(); p.text = sub; p.runs[0].font.size = Pt(14)
        p.runs[0].font.color.rgb = RGBColor(0x55, 0x5f, 0x6b)


def table(slide, df, x, y, w, h, font=12):
    shp = slide.shapes.add_table(len(df) + 1, len(df.columns), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, c in enumerate(df.columns):
        shp.cell(0, j).text = str(c)
    for i, row in enumerate(df.itertuples(index=False), 1):
        for j, v in enumerate(row):
            shp.cell(i, j).text = str(v)
    for cell in (shp.cell(i, j) for i in range(len(df) + 1) for j in range(len(df.columns))):
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(font)
    return shp


def bullets(slide, lines, x, y, w, h, size=14):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "• " + line; p.runs[0].font.size = Pt(size); p.space_after = Pt(6)


def pct(v):
    return f"{100 * v:.1f}%"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = json.load(open(C.RESULTS_DIR / "eval_main.json"))
    xai = pd.read_csv(C.RESULTS_DIR / "xai_summary.csv")
    abl_path = C.RESULTS_DIR / "eval_resnet18_flair_resnet18_t1gd_resnet18_t2w.json"
    abl = json.load(open(abl_path)) if abl_path.exists() else None
    split = pd.read_csv(C.SPLIT_FILE).split.value_counts()
    t = fig_split(); fig_size_curve(ev)

    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- slide 1: data
    s = prs.slides.add_slide(blank)
    title(s, "1. Data: patient-level split & 2D slices",
          "MSD Task01 / BraTS - 484 patients, FLAIR + T1gd + T2w stacked as 3 channels, 224x224")
    s.shapes.add_picture(str(OUT / "split.png"), Inches(0.5), Inches(1.6), width=Inches(7.2))
    df = pd.DataFrame({"Split": ["Train", "Val", "Test", "Total"],
                       "Patients": [split["train"], split["val"], split["test"], split.sum()],
                       "Slices": [*(t.sum(axis=1).astype(int)), int(t.values.sum())],
                       "Lesion": [*t[1].astype(int), int(t[1].sum())],
                       "No lesion": [*t[0].astype(int), int(t[0].sum())]})
    df["% positive"] = (100 * df["Lesion"] / df["Slices"]).round(1).astype(str) + "%"
    table(s, df, 7.9, 1.7, 5.0, 2.0, 12)
    bullets(s, ["70/15/15 split on patient IDs",
                "Per-volume z-score inside the brain mask, per sequence",
                f"Slices with brain area < {int(C.MIN_BRAIN_FRAC*100)}% of the slice are discarded",
                "Label = 1 if the slice contains any tumour pixel"],
            7.9, 4.1, 5.0, 3.0, 13)

    # ---- slide 2: classifiers
    s = prs.slides.add_slide(blank)
    title(s, "2. Lesion detection: 3 backbones, same pipeline",
          "Decision threshold chosen on validation by best F1")
    df = pd.DataFrame([{"Model": NAMES[r["run"]], "AUC": f"{r['test_auc']:.3f}", "F1": f"{r['test_f1']:.3f}",
                        "Sensitivity": pct(r["sensitivity"]), "Specificity": pct(r["specificity"]),
                        f"Sens. <{C.TINY_MAX}px": pct(r["sens_tiny"]),
                        "Sens. 1k-5k px": pct(r["sens_regular"])} for r in ev])
    table(s, df, 0.5, 1.6, 12.3, 1.6, 13)
    s.shapes.add_picture(str(OUT / "size_curve.png"), Inches(0.5), Inches(3.5), width=Inches(6.8))
    best = max(ev, key=lambda r: r["test_auc"])
    drops = [f"{NAMES[r['run']]}: {pct(r['sens_regular'])} -> {pct(r['sens_tiny'])}" for r in ev]
    bullets(s, [f"Best test AUC: {NAMES[best['run']]}, {best['test_auc']:.3f}",
                "Sensitivity, regular -> tiny lesions:", *drops,
                "Above 500 px every model detects ~99-100% of lesions",
                "Higher AUC does not mean better tiny-lesion recall"],
            7.5, 3.6, 5.4, 3.6, 13)

    # ---- slide 3: XAI
    s = prs.slides.add_slide(blank)
    title(s, "3. Weak localisation: Grad-CAM vs Grad-CAM++ vs Layer-CAM",
          "All test slices with a lesion")
    rows = []
    for _, r in xai.iterrows():
        for m in ["Grad-CAM", "Grad-CAM++", "Layer-CAM"]:
            rows.append({"Model": NAMES[r.run], "Method": m, "Pointing hit": pct(r[f"{m} hit"]),
                         "Hit, area ≥1000px": pct(r[f"{m} hit (area>=1000)"]),
                         "Energy-in-mask": pct(r[f"{m} energy"]), "Chance energy": pct(r.chance_energy)})
    table(s, pd.DataFrame(rows), 0.4, 1.5, 6.6, 4.6, 10)
    loc = xai.loc[xai["Grad-CAM++ hit"].idxmax()]          # best-localising backbone for the example figure
    bullets(s, [f"Best localisation: {NAMES[loc.run]}, {pct(loc['Grad-CAM++ hit'])} pointing hit; "
                f"{NAMES[best['run']]}, the best classifier, localises worst",
                "CAM variants differ little on the same backbone; energy-in-mask is 2-3x chance"],
            0.4, 6.2, 6.6, 1.2, 11)
    fig = C.FIG_DIR / f"xai_examples_{loc.run}.png"
    s.shapes.add_picture(str(fig), Inches(7.15), Inches(1.45), width=Inches(5.95))

    # ---- slide 4: ablation + open questions
    s = prs.slides.add_slide(blank)
    title(s, "4. Single-sequence ablation & open questions", "ResNet-18, one MR sequence as input")
    if abl:
        full = next(r for r in ev if r["run"] == "resnet18")
        df = pd.DataFrame([{"Input": NAMES[r["run"]], "AUC": f"{r['test_auc']:.3f}", "F1": f"{r['test_f1']:.3f}",
                            "Sensitivity": pct(r["sensitivity"]), "Specificity": pct(r["specificity"]),
                            "Sens. <50px": pct(r["sens_tiny"])} for r in [*abl, full]])
        df.loc[len(df) - 1, "Input"] = "FLAIR+T1gd+T2w"
        table(s, df, 0.5, 1.6, 7.0, 2.0, 13)
        bullets(s, ["FLAIR alone is close to the 3-channel input",
                    "T1gd alone is the weakest sequence"],
                7.8, 1.6, 5.1, 2.2, 13)
    bullets(s, ["Open questions for the supervisor:",
                "Keep the 25% brain-area filter?",
                "Is a 'whole tumour' target OK, or should we detect enhancing tumour / oedema separately?",
                "Report localisation per patient as well as per slice?",
                "Which second dataset for the 'various datasets' task?",
                "Add a Dice score between thresholded CAM and mask?"],
            0.5, 4.0, 12.3, 3.3, 14)

    prs.save(OUT / "progress_update.pptx")
    print("saved", OUT / "progress_update.pptx")


if __name__ == "__main__":
    main()
