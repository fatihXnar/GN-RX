"""KolektorSDD (the first Kolektor dataset) in the set format of this project, one set per cross-validation fold, without
resizing: every image keeps its pixels and is padded by mirroring to one common size.

KolektorSDD (Tabernik, Sela, Skvarc and Skocaj, J. Intell. Manuf. 2020; https://www.vicos.si/resources/kolektorsdd/):
50 items (kos01-kos50) with 8 or so grayscale images each, 500 pixels wide and 1,235-1,285 high, pixel masks of the
defects (PartN.jpg, PartN_label.bmp); 399 images, 52 with a defect. The code of Bozic et al. (2021) skips kos21_Part7,
which this release does not contain; the script would skip it too.

Protocol of Bozic et al. (2021), whose split files this script reads (their repository, splits/KSDD/split_33_<N>.pyb):
three folds over the items; each fold trains on 33 or 34 items and tests on the other 16 or 17, so every image is a
test image exactly once. Mixed supervision: of the training items, N (0, 5, 10, 15, 20, all) keep the pixel masks of
their defective images; the others have image labels only. Images without a defect always count as labeled.

Output per fold f: <out>/fold<f>/KSDD/train.pt and test.pt (validation.pt: a copy of a small stratified part of the
training images, only so that the loaders find it; nothing is chosen on KolektorSDD, the settings are those frozen on
KolektorSDD2). X (n, 2, H, W) uint8: the gray image and the valid channel (1 on the real pixels); Y (n, H, W) uint8,
0 in the padding; K zeros; train_mean / train_std over the real pixels of the training images (valid channel: 0, 1);
seg[N]: the training images whose pixel mask split N uses (the 33-item splits; N = 33 means all).
Padding: each image is centered in --size W H (504 x 1288: every image fits, both sides divisible by 8) and the border
is mirrored, as make_ksdd2_sets.py does.

  python scripts/make_ksdd_sets.py --src ../Data/Real/KolektorSDD --splits ../ref_bozic/mixed-segdec-net-comind2021-master/splits/KSDD \
      --out ../Data/Suite/real_ksdd
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from make_ksdd2_sets import pad_mirror

SEG = (0, 5, 10, 15, 20, 33)
EXCLUDED = {"kos21_Part7"}                           # left out by the code of Bozic et al. (input_ksdd.py)


def items(src: Path) -> dict[str, list[str]]:
    """{item: [image names in order]} without the excluded image."""
    out = {}
    for d in sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith("kos")):
        names = sorted(p.stem for p in d.glob("Part*.jpg"))
        out[d.name] = [n for n in names if f"{d.name}_{n}" not in EXCLUDED]
    return out


def read(src: Path, pairs: list[tuple[str, str]], size: tuple[int, int]):
    W, H = size
    X = np.zeros((len(pairs), 2, H, W), np.uint8)
    Y = np.zeros((len(pairs), H, W), np.uint8)
    sizes, corners = np.zeros((len(pairs), 2), np.int32), np.zeros((len(pairs), 2), np.int32)
    for i, (item, name) in enumerate(pairs):
        img = np.asarray(Image.open(src / item / f"{name}.jpg").convert("L"))
        gt = np.asarray(Image.open(src / item / f"{name}_label.bmp").convert("L")) > 0
        if gt.shape != img.shape:
            raise ValueError(f"{item}/{name}: mask {gt.shape} and image {img.shape} differ in size")
        h, w = gt.shape
        xp, (t, l) = pad_mirror(img, H, W)
        X[i, 0] = xp
        X[i, 1, t:t + h, l:l + w] = 1
        Y[i, t:t + h, l:l + w] = gt
        sizes[i], corners[i] = (w, h), (t, l)
    return X, Y, sizes, corners


def stats(X: np.ndarray):
    v = X[:, 1].astype(bool)
    px = X[:, 0][v].astype(np.float64)
    return (torch.tensor([px.mean(), 0.0], dtype=torch.float32), torch.tensor([px.std(), 1.0], dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="the folder with kos01 ... kos50")
    ap.add_argument("--splits", required=True, help="the folder with split_33_<N>.pyb of Bozic et al.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=[504, 1288], metavar=("W", "H"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    if a.size[0] % 8 or a.size[1] % 8:
        raise SystemExit("--size: both sides divisible by 8")
    src, out = Path(a.src), Path(a.out)
    its = items(src)
    splits = {n: pickle.load(open(Path(a.splits) / f"split_33_{n}.pyb", "rb")) for n in SEG}
    info = {}
    for f in a.folds:
        tr_items = sorted(it for it, _ in splits[33][0][f])
        te_items = sorted(it for it, _ in splits[33][1][f])
        for n in SEG:                                    # every split N uses the same items in a fold
            if sorted(it for it, _ in splits[n][0][f]) != sorted(tr_items) or sorted(it for it, _ in splits[n][1][f]) != sorted(te_items):
                raise SystemExit(f"split_33_{n}: fold {f} holds other items than split_33_33")
        if set(tr_items) & set(te_items) or set(tr_items) | set(te_items) != set(its):
            raise SystemExit(f"fold {f}: the items of training and test overlap or miss items")
        d = out / f"fold{f}" / "KSDD"
        d.mkdir(parents=True, exist_ok=True)
        tr_pairs = [(it, n) for it in tr_items for n in its[it]]
        te_pairs = [(it, n) for it in te_items for n in its[it]]
        Xa, Ya, Sa, Ca = read(src, tr_pairs, tuple(a.size))
        Xt, Yt, St, Ct = read(src, te_pairs, tuple(a.size))
        mean, std = stats(Xa)
        pos = Ya.reshape(len(Ya), -1).any(1)
        seg = {}
        for n in SEG:
            segmented = {it for it, s in splits[n][0][f] if s}
            seg[n] = torch.tensor([(not p) or (it in segmented) for (it, _), p in zip(tr_pairs, pos)])
        rng = np.random.default_rng(0)
        val = np.concatenate([rng.permutation(np.flatnonzero(pos))[:2], rng.permutation(np.flatnonzero(~pos))[:6]])
        for split, X, Y, S_, C_, pairs, sg in (("train", Xa, Ya, Sa, Ca, tr_pairs, seg),
                                                ("validation", Xa[val], Ya[val], Sa[val], Ca[val],
                                                 [tr_pairs[i] for i in val], {}),
                                                ("test", Xt, Yt, St, Ct, te_pairs, {})):
            torch.save({"X": torch.from_numpy(X), "Y": torch.from_numpy(Y), "K": torch.zeros(Y.shape, dtype=torch.uint8),
                        "train_mean": mean, "train_std": std, "valid_channel": True,
                        "names": [f"{it}_{n}" for it, n in pairs], "sizes": torch.from_numpy(S_),
                        "corners": torch.from_numpy(C_), "seg": sg}, d / f"{split}.pt")
        info[f"fold{f}"] = {"train images": len(tr_pairs), "train defective": int(pos.sum()), "test images": len(te_pairs),
                            "test defective": int(Yt.reshape(len(Yt), -1).any(1).sum()),
                            "masked defective images per N": {n: int((seg[n] & torch.from_numpy(pos)).sum()) for n in SEG},
                            "train_mean": float(mean[0]), "train_std": float(std[0])}
        print(f"fold {f}: {info[f'fold{f}']}", flush=True)
    info.update(size=a.size, excluded=sorted(EXCLUDED), source="KolektorSDD, splits of Bozic et al. 2021 (split_33_N)")
    (out / "info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
