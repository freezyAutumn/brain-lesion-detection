# Detection of brain lesions on MR images

ISEP project. A 2D slice classifier decides whether an axial MRI slice contains a lesion;
saliency maps (Grad-CAM, Grad-CAM++, Layer-CAM, occlusion, ViT attention rollout) are then
checked against the manual segmentation to see whether the model looks at the lesion.

Two datasets, same pipeline:

| Dataset | Disease | Patients | Sequences used | Source |
|---|---|---|---|---|
| BraTS (MSD Task01) | glioma | 484 | FLAIR, T1gd, T2w | http://medicaldecathlon.com |
| MS3SEG | multiple sclerosis | 100 | FLAIR, T1, T2 | Figshare 30393475 |

The datasets are not included. Download them and point `BRATS_DIR` / `MS3SEG_DIR` at the
unpacked folders (defaults in `src/config.py`).

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
$env:BRATS_DIR = "D:\BraTS\Task01_BrainTumour"
$env:MS3SEG_DIR = "D:\MS3SEG"
```

A CUDA GPU is required (bf16 mixed precision). Tested on Windows 10, Python 3.12, RTX 5070 Ti.

## Run

```powershell
.\run_pipeline.ps1
```

runs everything in order (about 8-10 h) and writes `data/`, `checkpoints/`, `results/`,
`report/` and `logs/` next to `src/`. Each step only reads files written by earlier steps,
so single steps can be re-run, e.g.

```powershell
cd src
python stats.py
$env:BL_VARIANT = "crop"; python xai_regions.py densenet121
```

`BL_VARIANT` selects the preprocessing variant: `base` (default), `crop`, `frac10`, `ms`, `ms_crop`.
Each variant has its own data, checkpoint and result sub-folder.

## Method

1. **Preprocessing** (`preprocess.py`, `preprocess_ms.py`): 3 sequences stacked as channels,
   z-score inside the brain (BraTS) or an Otsu head mask (MS3SEG, not skull-stripped), axial
   slices kept if brain area ≥ 25% of the slice, label = 1 if any lesion pixel, resize to 224x224
   (or tight square crop around the brain first), 70/15/15 split by patient, seed 42.
2. **Training** (`train.py`): ResNet-18, DenseNet-121, ConvNeXt-Tiny, ViT-Tiny (timm, ImageNet
   weights), BCE, AdamW + OneCycle, bf16; the checkpoint with the best validation AUC is kept.
3. **Evaluation** (`evaluate.py`, `metrics_extra.py`, `stats.py`): threshold = best F1 on
   validation, applied unchanged to the test set. AUC, PR-AUC, precision, recall, specificity,
   F1, balanced accuracy, MCC, ECE, Brier, by lesion size; 95% CI from 1,000 bootstrap resamples
   of test patients; DeLong, McNemar, Wilcoxon and Spearman tests; a slice-position-only control.
4. **Explanations** (`xai.py`, `xai_regions.py`, `occlusion.py`, `occlusion_ablation.py`,
   `vit_rollout.py`): pointing hit (peak inside the mask), energy in mask, Dice of the map ≥ 0.5,
   centroid distance, against whole tumour / tumour core / enhancing tumour.

## Files

| File | Role |
|---|---|
| `src/config.py` | paths, hyper-parameters, preprocessing variants |
| `src/preprocess.py` | BraTS NIfTI → normalised 224x224 slices + metadata |
| `src/preprocess_ms.py` | same for MS3SEG |
| `src/data.py` | PyTorch slice dataset |
| `src/train.py` | classifier training |
| `src/evaluate.py` | test predictions, threshold from validation |
| `src/metrics_extra.py` | extra metrics, threshold trade-off, slice-position control |
| `src/stats.py` | metrics by lesion size, calibration, bootstrap CI, paired tests |
| `src/xai.py` | Grad-CAM / Grad-CAM++ / Layer-CAM, whole tumour, example figures |
| `src/xai_regions.py` | the same maps scored per sub-region and on shallower layers |
| `src/occlusion.py` | occlusion sensitivity with two patch sizes |
| `src/occlusion_ablation.py` | occlusion: patch shape, stride, fill value |
| `src/vit_rollout.py` | ViT-Tiny attention rollout |
| `src/ms_ventricle_energy.py` | MS3SEG: share of saliency on lesions, normal WMH, ventricles |
| `src/qualitative.py` | zoom-in panels against the manual segmentation |
| `src/figures_v3.py` | sub-region bars, occlusion and method comparisons, size curves |
| `src/make_report*.py` | slide decks (python-pptx); each one reuses the previous |
| `run_pipeline.ps1` | runs everything in order |

## Main results (BraTS test set, 70 patients)

| Model | AUC (95% CI) | Recall < 50 px | Grad-CAM hit, whole tumour |
|---|---|---|---|
| ResNet-18 | 0.964 [0.939, 0.983] | 61.7% | 55.0% |
| DenseNet-121 | 0.969 [0.945, 0.986] | 51.7% | 66.8% |
| ConvNeXt-Tiny | 0.976 [0.962, 0.988] | 37.5% | 41.8% |
| ViT-Tiny | 0.969 [0.952, 0.982] | 60.8% | 81.5% (rollout) |

Detection is reliable except for lesions under 50 px; no saliency method localises those.
On MS3SEG a model that only sees the slice position reaches AUC 0.947, as high as the CNNs.
