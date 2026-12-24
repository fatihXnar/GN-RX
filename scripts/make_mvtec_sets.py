"""MVTec AD texture categories in the set format of this project (train.pt, validation.pt, test.pt per category).

MVTec AD (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0) has only defect-free training images, and test images with
pixel masks. The five texture categories (carpet, grid, leather, tile, wood) match the subject of this study.
Download the dataset yourself from https://www.mvtec.com/company/research/datasets/mvtec-ad (accept the licence
there) and extract it, so that <src>/<category>/train/good, <src>/<category>/test/<defect> and
<src>/<category>/ground_truth/<defect>/<name>_mask.png exist.

Images are resized to --size x --size (256 as in DRAEM: bilinear with antialiasing for the images, nearest for the
masks) and kept as 3 channels (grid is gray and is repeated). A share --val of the training images (random, seed 0)
becomes the validation split; all training images are defect-free, so the 0% models train in the one-class setting
of PaDiM and DRAEM. Channel mean and std come from the training split only. K is 0 everywhere (the defect types of
MVTec are not the five anomaly kinds of the synthetic benchmark); the defect name of every test image is stored in
"defects" / "defect".
Example:
  python scripts/make_mvtec_sets.py --src ../Data/Real/MVTecAD --out ../Data/Real/MVTec_256
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TEXTURES = ("carpet", "grid", "leather", "tile", "wood")


def read(path: Path, size: int, mask: bool = False) -> np.ndarray:
    img = Image.open(path)
    if mask:
        return (np.asarray(img.convert("L").resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)
    return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR, reducing_gap=None)).transpose(2, 0, 1)


def pngs(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".png") if folder.exists() else []


def save(path: Path, X, Y, mean, std, cat, split, size, extra=None):
    X = torch.from_numpy(np.stack(X)).float() / 255.0
    Y = torch.from_numpy(np.stack(Y))
    torch.save({"X": X.half(), "Y": Y, "K": torch.zeros_like(Y), "train_mean": mean, "train_std": std,
                "material": cat, "split": split, "size": size, "sources": ["MVTec AD"], **(extra or {})}, path)
    print(f"{path}: {len(X)} images, anomalous pixel share {float(Y.float().mean()):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the extracted MVTec AD folder (one subfolder per category)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="+", default=list(TEXTURES))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--val", type=float, default=0.1, help="share of the training images used for validation")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    missing = [c for c in a.categories if not (src / c / "train" / "good").exists()]
    if missing:
        raise SystemExit(f"MVTec AD categories not found under {src}: {missing}. Download the dataset from "
                         "https://www.mvtec.com/company/research/datasets/mvtec-ad and extract it there.")
    for cat in a.categories:
        d = out / cat
        if (d / "test.pt").exists() and not a.overwrite:
            continue
        d.mkdir(parents=True, exist_ok=True)
        good = pngs(src / cat / "train" / "good")
        perm = torch.randperm(len(good), generator=torch.Generator().manual_seed(0)).tolist()
        n_val = max(1, round(a.val * len(good)))
        val_i, tr_i = sorted(perm[:n_val]), sorted(perm[n_val:])
        Xtr = [read(good[i], a.size) for i in tr_i]
        Xf = torch.from_numpy(np.stack(Xtr)).float() / 255.0
        mean, std = Xf.mean(dim=(0, 2, 3)), Xf.std(dim=(0, 2, 3))
        zero = np.zeros((a.size, a.size), np.uint8)
        save(d / "train.pt", Xtr, [zero] * len(Xtr), mean, std, cat, "train", a.size)
        save(d / "validation.pt", [read(good[i], a.size) for i in val_i], [zero] * len(val_i), mean, std, cat,
             "validation", a.size)
        X, Y, names = [], [], []
        for defect in sorted(p.name for p in (src / cat / "test").iterdir() if p.is_dir()):
            for p in pngs(src / cat / "test" / defect):
                X.append(read(p, a.size))
                if defect == "good":
                    Y.append(zero)
                else:
                    m = src / cat / "ground_truth" / defect / f"{p.stem}_mask.png"
                    Y.append(read(m, a.size, mask=True) if m.exists() else zero)
                names.append(defect)
        defects = sorted(set(names))
        save(d / "test.pt", X, Y, mean, std, cat, "test", a.size,
             {"defects": defects, "defect": torch.tensor([defects.index(n) for n in names])})
        (d / "info.json").write_text(json.dumps({"train": len(tr_i), "validation": len(val_i), "test": len(X),
                                                 "defects": {k: names.count(k) for k in defects}}, indent=1))


if __name__ == "__main__":
    main()
