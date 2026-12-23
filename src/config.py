"""Central configuration shared by every script of the project.

All paths are plain-ASCII so that nibabel / OpenCV / PyTorch never trip on
non-English characters on Windows.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
import os

# raw datasets: set BRATS_DIR / MS3SEG_DIR to wherever they are unpacked
RAW_DIR = Path(os.environ.get("BRATS_DIR", r"D:\BraTS\Task01_BrainTumour"))   # MSD Task01 (BraTS 2016/17)
IMAGES_DIR = RAW_DIR / "imagesTr"                     # 4D NIfTI: (240, 240, 155, 4)
LABELS_DIR = RAW_DIR / "labelsTr"                     # 3D NIfTI: (240, 240, 155), labels 0..3

PROJECT_DIR = Path(__file__).resolve().parents[1]     # the folder that contains src/
SLICE_DIR = PROJECT_DIR / "data" / "slices"           # one .npy pair per patient
SPLIT_FILE = PROJECT_DIR / "data" / "splits.csv"      # patient_id -> train / val / test
META_ALL = PROJECT_DIR / "data" / "metadata_all.csv"  # every stored slice (brain_frac >= STORE_MIN_FRAC)
META_FILE = PROJECT_DIR / "data" / "metadata.csv"     # slices kept for the study (brain_frac >= MIN_BRAIN_FRAC)
CKPT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------- data
# MSD channel order (see dataset.json): 0 FLAIR, 1 T1w, 2 T1gd, 3 T2w
MODALITIES = {"FLAIR": 0, "T1gd": 2, "T2w": 3}
CHANNELS = [MODALITIES["FLAIR"], MODALITIES["T1gd"], MODALITIES["T2w"]]
IMG_SIZE = 224
SPLIT_RATIOS = (0.70, 0.15, 0.15)
SEED = 42

# A slice is kept when (non-zero brain pixels) / (all pixels of the 240x240 slice) >= 25 %.
MIN_BRAIN_FRAC = 0.25
# Slices between 5 % and 25 % are still written to disk so that the threshold can be
# changed later without re-running the (slow) NIfTI decoding.
STORE_MIN_FRAC = 0.05

# Lesion-size buckets (pixels counted on the ORIGINAL 240x240 grid)
TINY_MAX = 50              # "micro" tumours:   1 .. 49 px
REGULAR_RANGE = (1000, 5000)  # "regular" tumours: 1000 .. 5000 px

# ---------------------------------------------------------------- training
MODELS = {
    "resnet18": "resnet18.a1_in1k",
    "densenet121": "densenet121.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
}
# attention-map control (phase 6): not part of the main 3-model comparison
EXTRA_MODELS = {"vit_tiny": "vit_tiny_patch16_224.augreg_in21k_ft_in1k"}
EPOCHS = 12
BATCH_SIZE = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 6

# ---------------------------------------------------------------- sub-regions
# MSD Task01 label convention (differs from raw BraTS 1/2/4):
#   1 = oedema, 2 = non-enhancing tumour / necrosis, 3 = enhancing tumour
REGIONS = {
    "WT": (1, 2, 3),   # whole tumour
    "TC": (2, 3),      # tumour core
    "ET": (3,),        # enhancing tumour
}

# ---------------------------------------------------------------- preprocessing variants
# Select with the environment variable BL_VARIANT; every variant writes its
# checkpoints and results to its own sub-folder so the baseline is never overwritten.
#   base   : 25 % brain-area filter, full 240x240 slice resized to 224
#   crop   : same slices, cropped to a square around the brain before resizing
#   frac10 : brain-area filter relaxed to 10 %
import os as _os

VARIANT = _os.environ.get("BL_VARIANT", "base")
DATASET = "ms3seg" if VARIANT.startswith("ms") else "brats"

# ---------------------------------------------------------------- second dataset: MS3SEG
# Figshare 30393475 (CC BY 4.0): 100 MS patients, FLAIR + registered T1 + T2,
# 256x256x18-20, 0.9 x 0.9 x ~7 mm. Masks: abWMH = MS lesions (used as the target),
# nWMH = normal white-matter hyperintensities, Vent = ventricles (both ignored as targets).
MS_RAW = Path(os.environ.get("MS3SEG_DIR", r"D:\MS3SEG"))
MS_IMAGES = MS_RAW / "MS_100_patient_preprocessed"
MS_MASKS = MS_RAW / "MS_100_patient_masks"
MS_SEQUENCES = ["FLAIR", "T1WI_reg", "T2WI_reg"]   # stacked as the 3 input channels
if DATASET == "ms3seg":
    _d = PROJECT_DIR / "data" / "ms3seg"
    SPLIT_FILE = _d / "splits.csv"
    SLICE_DIR = _d / ("slices_crop" if VARIANT == "ms_crop" else "slices")
    META_ALL = _d / ("metadata_crop_all.csv" if VARIANT == "ms_crop" else "metadata_all.csv")
    META_FILE = _d / ("metadata_crop.csv" if VARIANT == "ms_crop" else "metadata.csv")
    REGIONS = {"Lesion": (1,)}   # label map: 1 MS lesion, 2 normal WMH, 3 ventricle
    CKPT_DIR = CKPT_DIR / VARIANT
    RESULTS_DIR = RESULTS_DIR / VARIANT
    FIG_DIR = RESULTS_DIR / "figures"
elif VARIANT == "crop":
    SLICE_DIR = PROJECT_DIR / "data" / "slices_crop"
    META_ALL = PROJECT_DIR / "data" / "metadata_crop_all.csv"
    META_FILE = PROJECT_DIR / "data" / "metadata_crop.csv"
elif VARIANT == "frac10":
    MIN_BRAIN_FRAC = 0.10
    META_FILE = PROJECT_DIR / "data" / "metadata_frac10.csv"
elif VARIANT != "base":
    raise ValueError(f"unknown BL_VARIANT {VARIANT}")
if VARIANT in ("crop", "frac10"):
    CKPT_DIR = CKPT_DIR / VARIANT
    RESULTS_DIR = RESULTS_DIR / VARIANT
    FIG_DIR = RESULTS_DIR / "figures"
