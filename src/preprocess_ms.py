"""Phase 4.1 - MS3SEG preprocessing, aligned with the BraTS pipeline.

Same steps as preprocess.py, with the differences this dataset forces:
  * sequences: FLAIR + T1 + T2 (registered to FLAIR); MS3SEG has no contrast-enhanced T1
  * the volumes are NOT skull-stripped, so the "brain mask" of the BraTS pipeline is
    replaced by a HEAD foreground mask (Otsu threshold on FLAIR, holes filled,
    largest connected component per slice)
  * target = abWMH mask (MS lesions); normal WMH and ventricles are kept in the label
    map for display only (label map: 1 lesion, 2 normal WMH, 3 ventricle)
  * lesion area counted on the original 256x256 grid (0.9 mm pixels)

Usage:
  set BL_VARIANT=ms      & python src/preprocess_ms.py     resize the full slice to 224
  set BL_VARIANT=ms_crop & python src/preprocess_ms.py     square crop around the head first
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as C
from preprocess import resize, square_brain_box, zscore_in_brain

assert C.DATASET == "ms3seg", "set BL_VARIANT=ms or ms_crop"
CROP = C.VARIANT == "ms_crop"


def make_split():
    """70/15/15 split on the 100 patient IDs, seed 42, shared by ms and ms_crop."""
    if C.SPLIT_FILE.exists():
        return pd.read_csv(C.SPLIT_FILE, dtype={"patient_id": str})
    ids = sorted(p.name for p in C.MS_IMAGES.iterdir() if p.is_dir())
    ids = list(np.random.default_rng(C.SEED).permutation(ids))
    n = len(ids); n_tr = int(round(n * 0.70)); n_va = int(round(n * 0.15))
    split = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
    df = pd.DataFrame({"patient_id": ids, "split": split}).sort_values("patient_id")
    C.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.SPLIT_FILE, index=False)
    return df


def head_mask(flair):
    """Foreground (head) mask of a 3D FLAIR volume: Otsu + hole filling + largest component."""
    v = np.clip(flair, 0, np.percentile(flair, 99.5))
    u8 = (255 * v / (v.max() + 1e-8)).astype(np.uint8)
    t, _ = cv2.threshold(u8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = u8 > t
    out = np.zeros_like(m)
    for z in range(m.shape[2]):
        s = ndimage.binary_closing(m[:, :, z], iterations=2)
        s = ndimage.binary_fill_holes(s)
        lab, n = ndimage.label(s)
        if n:
            sizes = ndimage.sum(s, lab, range(1, n + 1))
            out[:, :, z] = lab == (1 + int(np.argmax(sizes)))
    return out


def load_mask(pid, kind):
    return np.asarray(nib.load(C.MS_MASKS / f"{kind}_Masks" / pid / f"{pid}_{kind}_Mask.nii.gz").dataobj) > 0


def process_patient(args):
    pid, split = args
    vols = [np.asarray(nib.load(C.MS_IMAGES / pid / f"{pid}_{s}.nii.gz").dataobj, dtype=np.float32)
            for s in C.MS_SEQUENCES]
    head = head_mask(vols[0])
    vols = [zscore_in_brain(v, head) for v in vols]          # z-score inside the head mask
    lesion, nwmh, vent = (load_mask(pid, k) for k in ("abWMH", "nWMH", "Vent"))
    seg = np.zeros(lesion.shape, np.uint8)
    seg[vent] = 3; seg[nwmh] = 2; seg[lesion] = 1             # lesion has priority where masks overlap

    store_min = C.MIN_BRAIN_FRAC if CROP else C.STORE_MIN_FRAC
    imgs, masks, segs, rows = [], [], [], []
    for z in range(head.shape[2]):
        frac = round(float(head[:, :, z].mean()), 4)
        if frac < store_min:
            continue
        h2, s2 = head[:, :, z].T, seg[:, :, z].T
        area = int((s2 == 1).sum())
        win = square_brain_box(h2) if CROP else (0, h2.shape[0], 0, h2.shape[1])
        crop_ = lambda a: a[win[0]:win[1], win[2]:win[3]]
        s224 = resize(crop_(s2), cv2.INTER_NEAREST)
        m224 = (s224 == 1).astype(np.uint8)
        imgs.append(np.stack([resize(crop_(v[:, :, z].T), cv2.INTER_LINEAR) for v in vols]).astype(np.float16))
        masks.append(m224); segs.append(s224)
        rows.append(dict(patient_id=pid, split=split, slice_z=z, array_idx=len(rows), label=int(area > 0),
                         lesion_area=area, lesion_area_224=int(m224.sum()), tc_area=0, et_area=0,
                         brain_frac=frac, crop_side=int(win[1] - win[0])))
    if rows:
        np.save(C.SLICE_DIR / f"{pid}_img.npy", np.stack(imgs))
        np.save(C.SLICE_DIR / f"{pid}_mask.npy", np.stack(masks))
        np.save(C.SLICE_DIR / f"{pid}_seg.npy", np.stack(segs))
    return rows, pid, int(head.shape[2])


def main():
    C.SLICE_DIR.mkdir(parents=True, exist_ok=True)
    split = make_split()
    rows, depth = [], {}
    with Pool(8) as pool:
        for r, pid, d in tqdm(pool.imap_unordered(process_patient, list(zip(split.patient_id, split.split))),
                              total=len(split)):
            rows.extend(r); depth[pid] = d
    meta = pd.DataFrame(rows).sort_values(["patient_id", "slice_z"]).reset_index(drop=True)
    meta.to_csv(C.META_ALL, index=False)
    kept = meta[meta.brain_frac >= C.MIN_BRAIN_FRAC].reset_index(drop=True)
    kept.to_csv(C.META_FILE, index=False)
    assert kept.groupby("patient_id")["split"].nunique().max() == 1
    print("patients", len(split), "axial slices", sum(depth.values()), "kept", len(kept),
          "patients with slices", kept.patient_id.nunique())
    print(kept.groupby(["split", "label"]).size().unstack())
    pos = kept[kept.label == 1].lesion_area
    print("lesion area per positive slice: median", int(pos.median()), " <50px:", int((pos < 50).sum()),
          " <200px:", int((pos < 200).sum()), " of", len(pos))


if __name__ == "__main__":
    main()
