"""Step 2 - patient-level split + 3D -> 2D axial slice extraction.

For every patient:
  1. load the 4D MRI volume and its tumour label map,
  2. z-score each of FLAIR / T1gd / T2w over the brain voxels of that volume only,
  3. cut axial slices, (optionally crop to the brain), resize to 224x224 and stack the
     3 sequences as RGB-like channels,
  4. label a slice 1 if its mask has any tumour pixel, 0 otherwise, and record the lesion area,
  5. write images / binary masks / multi-class label maps as .npy files per patient
     (memory-mappable for fast loading).

Usage:
  python src/preprocess.py               full baseline preprocessing
  python src/preprocess.py --seg-only    only add the multi-class label maps (<pid>_seg.npy)
                                         to an existing baseline, same slice indexing
  set BL_VARIANT=crop   & python src/preprocess.py     tight-crop variant (own folder)
  set BL_VARIANT=frac10 & python src/preprocess.py --meta-only
                                         10 % brain-area index built from metadata_all.csv
"""
import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as C


def make_split():
    """Shuffle the 484 patient IDs once and cut them 70/15/15.

    The split is done on PATIENTS, never on slices, so that no patient can
    contribute slices to two different subsets (no data leakage).
    The file is shared by every preprocessing variant.
    """
    if C.SPLIT_FILE.exists():
        return pd.read_csv(C.SPLIT_FILE)
    ids = sorted(p.name.replace(".nii.gz", "") for p in C.IMAGES_DIR.glob("BRATS_*.nii.gz"))
    rng = np.random.default_rng(C.SEED)
    ids = list(rng.permutation(ids))
    n = len(ids)
    n_tr = int(round(n * C.SPLIT_RATIOS[0]))
    n_va = int(round(n * C.SPLIT_RATIOS[1]))
    split = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
    df = pd.DataFrame({"patient_id": ids, "split": split}).sort_values("patient_id")
    C.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.SPLIT_FILE, index=False)
    return df


def zscore_in_brain(vol, brain):
    """Z-score normalisation using only brain voxels; background stays at 0."""
    v = vol[brain]
    out = np.zeros_like(vol, dtype=np.float32)
    out[brain] = (v - v.mean()) / (v.std() + 1e-8)
    return out


def square_brain_box(brain2d):
    """Smallest square window containing every brain pixel of the slice.

    A square (rather than the raw bounding rectangle) keeps the aspect ratio,
    so the brain is magnified but not distorted when resized to 224x224.
    """
    ys, xs = np.nonzero(brain2d)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    H, W = brain2d.shape
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ys0 = int(np.clip(cy - side // 2, 0, H - side))
    xs0 = int(np.clip(cx - side // 2, 0, W - side))
    return ys0, ys0 + side, xs0, xs0 + side


def resize(a, interp):
    return cv2.resize(a, (C.IMG_SIZE, C.IMG_SIZE), interpolation=interp)


def process_patient(args, crop=False, seg_only=False):
    pid, split = args
    img = np.asarray(nib.load(C.IMAGES_DIR / f"{pid}.nii.gz").dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(C.LABELS_DIR / f"{pid}.nii.gz").dataobj).astype(np.uint8)
    brain = (img != 0).any(-1)                       # (240, 240, 155) brain mask, any sequence
    vols = None if seg_only else [zscore_in_brain(img[..., c], brain) for c in C.CHANNELS]
    store_min = C.MIN_BRAIN_FRAC if crop else C.STORE_MIN_FRAC

    imgs, masks, segs, rows = [], [], [], []
    for z in range(brain.shape[2]):
        # brain pixels / all pixels of the slice; rounded exactly as stored in the index,
        # so every variant applies the threshold to the same number
        frac = round(float(brain[:, :, z].mean()), 4)
        if frac < store_min:
            continue
        # NIfTI is (x, y); transpose so the slice displays the usual radiological way
        b2 = brain[:, :, z].T
        s2 = seg[:, :, z].T
        area = int((s2 > 0).sum())                   # lesion area on the ORIGINAL 240x240 grid
        win = square_brain_box(b2) if crop else (0, b2.shape[0], 0, b2.shape[1])
        crop_ = lambda a: a[win[0]:win[1], win[2]:win[3]]
        s224 = resize(crop_(s2), cv2.INTER_NEAREST)  # multi-class labels: nearest neighbour
        m224 = (s224 > 0).astype(np.uint8)
        segs.append(s224)
        if not seg_only:
            chans = [resize(crop_(v[:, :, z].T), cv2.INTER_LINEAR) for v in vols]  # images: bilinear
            imgs.append(np.stack(chans).astype(np.float16))
            masks.append(m224)
        rows.append(dict(patient_id=pid, split=split, slice_z=z, array_idx=len(rows),
                         label=int(area > 0), lesion_area=area, lesion_area_224=int(m224.sum()),
                         tc_area=int(np.isin(s2, C.REGIONS["TC"]).sum()),
                         et_area=int(np.isin(s2, C.REGIONS["ET"]).sum()),
                         brain_frac=round(frac, 4), crop_side=int(win[1] - win[0])))
    if not rows:   # no slice passes the brain-area filter (7 small-head patients at 25 %)
        return rows
    np.save(C.SLICE_DIR / f"{pid}_seg.npy", np.stack(segs))
    if not seg_only:
        np.save(C.SLICE_DIR / f"{pid}_img.npy", np.stack(imgs))
        np.save(C.SLICE_DIR / f"{pid}_mask.npy", np.stack(masks))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-only", action="store_true")
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()

    if args.meta_only:   # e.g. frac10: re-filter the already stored slices, no image work
        meta = pd.read_csv(C.META_ALL)
        kept = meta[meta.brain_frac >= C.MIN_BRAIN_FRAC].reset_index(drop=True)
        kept.to_csv(C.META_FILE, index=False)
        print(kept.groupby(["split", "label"]).size().unstack())
        return

    C.SLICE_DIR.mkdir(parents=True, exist_ok=True)
    split = make_split()
    jobs = list(zip(split["patient_id"], split["split"]))
    fn = partial(process_patient, crop=(C.VARIANT == "crop"), seg_only=args.seg_only)
    rows = []
    with Pool(8) as pool:
        for r in tqdm(pool.imap_unordered(fn, jobs), total=len(jobs)):
            rows.extend(r)
    meta = pd.DataFrame(rows).sort_values(["patient_id", "slice_z"]).reset_index(drop=True)

    if args.seg_only:
        # add sub-region areas to the existing index files without touching their indexing
        extra = meta[["patient_id", "slice_z", "array_idx", "tc_area", "et_area"]]
        for f in (C.META_ALL, C.META_FILE):
            old = pd.read_csv(f).drop(columns=["tc_area", "et_area"], errors="ignore")
            new = old.merge(extra, on=["patient_id", "slice_z", "array_idx"], how="left", validate="1:1")
            assert new.tc_area.notna().all()
            new.to_csv(f, index=False)
        print("label maps written for", meta.patient_id.nunique(), "patients")
        return

    meta.to_csv(C.META_ALL, index=False)
    kept = meta[meta.brain_frac >= C.MIN_BRAIN_FRAC].reset_index(drop=True)
    kept.to_csv(C.META_FILE, index=False)
    # sanity check: each patient lives in exactly one split
    assert kept.groupby("patient_id")["split"].nunique().max() == 1
    print(kept.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
