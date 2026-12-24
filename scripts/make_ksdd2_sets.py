"""KolektorSDD2 in the set format of this project (train.pt, validation.pt, test.pt in <out>/KSDD2), without
resizing: every image keeps its pixels and is padded by mirroring to one common size.

KolektorSDD2 (Bozic, Tabernik and Skocaj, Computers in Industry 2021; CC BY-NC-SA 4.0): real images of
production surfaces with pixel masks of the defects. 2,331 training images (246 with defects) and 1,004 test images
(110 with defects), RGB, 184-241 pixels wide and 597-665 high (median 229 x 637). Download
https://go.vicos.si/kolektorsdd2 (KolektorSDD2.zip) and pass the zip or the folder it extracts to (train/, test/ with
<id>.png and <id>_GT.png, and the files split_weakly_<N>.pyb of the official splits).

Padding: each image is centered in --size W H (248 x 672 by default: every image fits, both sides divisible by 8
for the three pooling levels) and the border is filled by mirroring the image (numpy "reflect"). A fourth
channel of X marks the real pixels (1) and the padding (0); train_gnrx.py reads it (valid_channel) and leaves the
padding out of the RX statistics, the loss and the metrics, while the encoder sees the mirrored border as context.
The defect masks are 0 in the padding.

Splits: a share --val of the official training images (random, seed 0, stratified: the same share of the images
with and without defects) becomes the validation split; the screens decide on it, and the official test split is
read once. --val 0 writes the whole official training set as train.pt (final runs; validation.pt is then a copy of
a small stratified part, only so that the loader finds it). Channel mean and std come from the real pixels of the
training split (the valid channel: mean 0, std 1). K is 0 everywhere (no anomaly kinds).

Official label splits ("mixed supervision"): seg[N] (N = 0, 16, 53, 126, 246) marks the training images whose
pixel mask the official split N uses: all images without defects and N images with defects. train_gnrx.py
--seg-split N takes these as the labeled images (the other defective images stay unlabeled). In the 80% training
split of the screens, seg[N] holds the official choice restricted to that split (about 0.8 N defective images).

Example:
  python scripts/make_ksdd2_sets.py --src ../Data/Real/KolektorSDD2 --out ../Data/Suite/real
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SPLITS = (0, 16, 53, 126, 246)


class Source:
    """The files of the dataset, from the zip or from the extracted folder."""

    def __init__(self, src: Path):
        self.zip = zipfile.ZipFile(src) if src.suffix.lower() == ".zip" else None
        self.root = src
        if self.zip:                                     # the zip may hold one top folder
            tops = {n.split("/")[0] for n in self.zip.namelist() if "/" in n}
            self.prefix = "" if {"train", "test"} <= tops else (next(iter(tops)) + "/")

    def _read(self, rel: str) -> bytes:
        return self.zip.read(self.prefix + rel) if self.zip else (self.root / rel).read_bytes()

    def names(self, split: str) -> list[str]:
        if self.zip:
            pre = f"{self.prefix}{split}/"
            files = [n[len(pre):] for n in self.zip.namelist() if n.startswith(pre) and n.endswith(".png")]
        else:
            files = [p.name for p in (self.root / split).iterdir() if p.suffix == ".png"]
        # the release holds one duplicate pair, "10301 (copy).png" and "10301_GT (copy).png", identical to 10301
        return sorted(n[:-4] for n in files if not n.endswith("_GT.png") and n[:-4].isdigit())

    def image(self, split: str, name: str) -> Image.Image:
        return Image.open(io.BytesIO(self._read(f"{split}/{name}.png")))

    def official(self, n: int) -> dict[int, bool] | None:
        """The official split N: {training image id: its pixel mask is used}, or None if the file is missing."""
        try:
            tr, _ = pickle.loads(self._read(f"split_weakly_{n}.pyb"))
        except (FileNotFoundError, KeyError):
            return None
        return {int(i): bool(f) for i, f in tr}


def pad_mirror(a: np.ndarray, H: int, W: int) -> tuple[np.ndarray, tuple[int, int]]:
    """a (h, w[, c]) centered in H x W, the border mirrored ("reflect": the edge pixel is not repeated). Returns
    the padded array and the top-left corner of the image in it."""
    h, w = a.shape[:2]
    if h > H or w > W:
        raise ValueError(f"an image of {w} x {h} does not fit into {W} x {H} (--size)")
    t, l = (H - h) // 2, (W - w) // 2
    pads = ((t, H - h - t), (l, W - w - l)) + (((0, 0),) if a.ndim == 3 else ())
    return np.pad(a, pads, mode="reflect"), (t, l)


def read(src: Source, split: str, names: list[str], size: tuple[int, int]):
    """X (n, 4, H, W) uint8 (RGB and the valid channel), Y (n, H, W) uint8 (0 in the padding), the original sizes
    (n, 2: width, height) and the top-left corners (n, 2: row, column)."""
    W, H = size
    X = np.zeros((len(names), 4, H, W), np.uint8)
    Y = np.zeros((len(names), H, W), np.uint8)
    sizes, corners = np.zeros((len(names), 2), np.int32), np.zeros((len(names), 2), np.int32)
    for i, n in enumerate(names):
        img = np.asarray(src.image(split, n).convert("RGB"))
        gt = np.asarray(src.image(split, n + "_GT").convert("L")) > 0
        if gt.shape != img.shape[:2]:
            raise ValueError(f"{split}/{n}: mask {gt.shape} and image {img.shape[:2]} differ in size")
        h, w = gt.shape
        xp, (t, l) = pad_mirror(img, H, W)
        X[i, :3] = xp.transpose(2, 0, 1)
        X[i, 3, t:t + h, l:l + w] = 1
        Y[i, t:t + h, l:l + w] = gt
        sizes[i], corners[i] = (w, h), (t, l)
    return X, Y, sizes, corners


def split_validation(Y: np.ndarray, share: float, seed: int = 0) -> np.ndarray:
    """Boolean mask of the validation images: the same share of the images with and without defects."""
    rng = np.random.default_rng(seed)
    pos = Y.reshape(len(Y), -1).any(1)
    val = np.zeros(len(Y), bool)
    for group in (np.flatnonzero(pos), np.flatnonzero(~pos)):
        val[rng.permutation(group)[:int(round(share * len(group)))]] = True
    return val


def channel_stats(X: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of the RGB channels over the real pixels (valid channel 1); (0, 1) for the valid channel."""
    s1, s2, n = np.zeros(3), np.zeros(3), 0
    for x in X:                                          # image by image (memory)
        v = x[3].astype(bool)
        px = x[:3][:, v].astype(np.float64)
        s1, s2, n = s1 + px.sum(1), s2 + (px * px).sum(1), n + px.shape[1]
    mean, std = s1 / n, np.sqrt(s2 / n - (s1 / n) ** 2)
    return (torch.tensor(list(mean) + [0.0], dtype=torch.float32),
            torch.tensor(list(std) + [1.0], dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="KolektorSDD2.zip or the folder with train/, test/ and the splits")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, nargs=2, default=[248, 672], metavar=("W", "H"))
    ap.add_argument("--val", type=float, default=0.2, help="share of the training images used for validation")
    ap.add_argument("--name", default="KSDD2", help="folder name under --out")
    a = ap.parse_args()
    if a.size[0] % 8 or a.size[1] % 8:
        raise SystemExit("--size: both sides divisible by 8 (three pooling levels)")
    src, out = Source(Path(a.src)), Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    names_tr, names_te = src.names("train"), src.names("test")
    Xa, Ya, Sa, Ca = read(src, "train", names_tr, tuple(a.size))
    Xt, Yt, St, Ct = read(src, "test", names_te, tuple(a.size))
    official = {n: src.official(n) for n in SPLITS}
    val = split_validation(Ya, a.val if a.val > 0 else 0.05)
    tr = ~val if a.val > 0 else np.ones(len(Ya), bool)
    mean, std = channel_stats(Xa[tr])
    info = {}
    for split, keep, X, Y, S_, C_, names in (
            ("train", tr, Xa, Ya, Sa, Ca, names_tr), ("validation", val, Xa, Ya, Sa, Ca, names_tr),
            ("test", np.ones(len(Yt), bool), Xt, Yt, St, Ct, names_te)):
        ids = [n for n, k in zip(names, keep) if k]
        pos = Y[keep].reshape(int(keep.sum()), -1).any(1)
        seg = {}
        if split != "test":
            for n, off in official.items():
                if off is not None:                      # images missing from the split file: not labeled
                    seg[n] = torch.tensor([off.get(int(i), False) for i in ids])
        torch.save({"X": torch.from_numpy(X[keep]), "Y": torch.from_numpy(Y[keep]),
                    "K": torch.zeros(Y[keep].shape, dtype=torch.uint8), "train_mean": mean, "train_std": std,
                    "valid_channel": True, "names": ids, "sizes": torch.from_numpy(S_[keep]),
                    "corners": torch.from_numpy(C_[keep]), "seg": seg}, out / f"{split}.pt")
        real = X[keep][:, 3].astype(bool)
        info[split] = {"images": int(keep.sum()), "with defects": int(pos.sum()),
                       "defect share of real pixels": float(Y[keep][real].mean()),
                       "padding share": float(1 - real.mean()),
                       "labeled defective images per official split": {n: int((v & torch.from_numpy(pos)).sum())
                                                                      for n, v in seg.items()}}
        print(f"{split}: {info[split]}")
    info.update(size=a.size, val_share=a.val, train_mean=mean.tolist(), train_std=std.tolist())
    (out / "info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
