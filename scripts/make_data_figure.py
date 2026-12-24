"""Figure of the data (paper Fig. on the data sets): synthetic sources and test crops, and KolektorSDD2 images.

Row 1: a central 64 x 64 window (--detail, the size of the test crops) of one test source image of each material, at native resolution.
Row 2: one 64 x 64 test crop of each material, regenerated exactly as in the test sets (cnrx/data/textures.py,
       make_split with the defaults of scripts/make_texture_sets.py). The anomaly kinds cycle over the materials
       (foreign, size, color, line, smooth, none); for each material the test crop with the largest anomaly
       whose pixels are all of its kind is shown (the first crop without anomaly for "none").
Row 3: six KolektorSDD2 training images (--ksdd2-ids), turned to landscape: one without a defect and five
       defects of increasing area. By default these are the defect images at the 10th, 50th, 75th and 95th
       percentile of defect area and the largest one (29.8% of the image), so the range of defect sizes shows.
--ksdd2-only (27 Nov 2026; the synthetic textures are internal data, not in the paper): row 3 alone.
Ground truth is drawn as a contour. Needs only the source images and the KolektorSDD2 files (no trained models).
Example (from the Code folder):
  python scripts/make_data_figure.py --synthetic ../Data/Synthetic --ksdd2 ../Data/Real/KolektorSDD2 \
      --out paper/figures/data_examples
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import numpy as np

from cnrx.data.textures import KINDS, MATERIALS, list_sources, load_source, make_split

CYCLE = ("foreign", "size", "color", "line", "smooth", "none")


def pick(Y, K, kind, min_pixels):
    """'none': the first crop without anomaly. A kind: among the crops whose anomalous pixels are all of that kind,
    the one with the most anomalous pixels (at least min_pixels), so the kind is clearly visible."""
    best, best_n = None, min_pixels - 1
    for i in range(len(Y)):
        a = Y[i].bool()
        if kind == "none":
            if not a.any():
                return i
            continue
        n = int(((K[i] == KINDS.index(kind)) & a).sum())
        if a.any() and n == int(a.sum()) and n > best_n:
            best, best_n = i, n
    return best


def ksdd2_image(folder: Path, name: str):
    """A KolektorSDD2 training image and its mask, turned to landscape (the images are about 230 x 640, portrait).
    The image is contrast stretched for display (0.5 and 99.5 percentiles to 0 and 1)."""
    from PIL import Image
    x = np.asarray(Image.open(folder / "train" / f"{name}.png").convert("RGB"))
    y = np.asarray(Image.open(folder / "train" / f"{name}_GT.png").convert("L")) > 0
    lo, hi = np.percentile(x, (0.5, 99.5))       # the images are dark: a linear stretch for display only
    x = np.clip((x.astype(float) - lo) / max(hi - lo, 1.0), 0, 1)
    return np.rot90(x), np.rot90(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default="../Data/Synthetic", help="folder with Train, Validation, Test sources")
    ap.add_argument("--ksdd2", default="../Data/Real/KolektorSDD2")
    ap.add_argument("--n-test", type=int, default=200, help="test crops per material, as in the test sets")
    ap.add_argument("--ksdd2-ids", default="10000,10729,11025,10301,10382,10309",
                    help="six KolektorSDD2 training images: none without defect first, then increasing defect area")
    ap.add_argument("--min-pixels", type=int, default=150)
    ap.add_argument("--detail", type=int, default=64, help="side of the central source window in row (a)")
    ap.add_argument("--out", default="paper/figures/data_examples")
    ap.add_argument("--ksdd2-only", action="store_true", help="only the KolektorSDD2 row (no synthetic data needed)")
    a = ap.parse_args()
    root = Path(a.synthetic)
    sources, crops, meta = [], [], {"synthetic": [], "ksdd2": []}
    for j, mat in enumerate([] if a.ksdd2_only else MATERIALS):
        paths = list_sources(root, mat, "Test")
        src = load_source(paths[0])                              # (3, 768, 768) in [0, 1]
        h, w_ = src.shape[1:]
        y0, x0 = (h - a.detail) // 2, (w_ - a.detail) // 2               # a central window at native resolution
        sources.append((mat, src[:, y0:y0 + a.detail, x0:x0 + a.detail].permute(1, 2, 0).numpy()))
        X, Y, K, _ = make_split(root, mat, "Test", a.n_test, seed=0)
        kind = CYCLE[j % len(CYCLE)]
        i = pick(Y, K, kind, a.min_pixels)
        if i is None:
            kind, i = "none", pick(Y, K, "none", 0)
        crops.append((mat, kind, X[i].permute(1, 2, 0).clamp(0, 1).numpy(), Y[i].numpy().astype(bool)))
        meta["synthetic"].append({"material": mat, "source": paths[0].name, "kind": kind, "test index": int(i)})
        print(f"{mat}: {kind}, test crop {i}", flush=True)
    real = []
    for name in a.ksdd2_ids.split(","):
        x, y = ksdd2_image(Path(a.ksdd2), name.strip())
        real.append((x, y))
        meta["ksdd2"].append({"image": name.strip(), "defect area %": round(100 * float(y.mean()), 2)})
    if len(real) != 6:
        raise SystemExit(f"--ksdd2-ids must name 6 images, not {len(real)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "pdf.fonttype": 42})
    n = 12
    w = 7.16
    cell = (w - 0.25) / n
    hr = 0.74                                      # row (c): two cells wide, landscape images of about 640 x 230
    if a.ksdd2_only:
        fig = plt.figure(figsize=(w, hr * cell + 0.22))
        gs = fig.add_gridspec(1, n, wspace=0.05, left=0.005, right=0.995, top=0.86, bottom=0.02)
        axs = [[], [], [fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(6)]]
    else:
        fig = plt.figure(figsize=(w, (2 + hr) * cell + 0.62))
        gs = fig.add_gridspec(3, n, height_ratios=[1, 1, hr], wspace=0.05, hspace=0.42, left=0.03, right=0.997,
                              top=0.93, bottom=0.02)
        axs = [[fig.add_subplot(gs[r, k]) for k in range(n)] for r in range(2)]
        axs.append([fig.add_subplot(gs[2, 2 * k:2 * k + 2]) for k in range(6)])
    for k in range(0 if a.ksdd2_only else n):
        mat, img = sources[k]
        axs[0][k].imshow(img, interpolation="nearest"); axs[0][k].set_title(mat, fontsize=6, pad=2)
        mat, kind, x, y = crops[k]
        axs[1][k].imshow(x, interpolation="nearest")
        if y.any():
            axs[1][k].contour(y.astype(float), levels=[0.5], colors="#38d6ff", linewidths=0.6)
        axs[1][k].set_title(kind if kind != "none" else "no anomaly", fontsize=6, pad=2)
    for k, (x, y) in enumerate(real):
        ax = axs[2][k]
        ax.imshow(x, interpolation="none")
        if y.any():
            ax.contour(y.astype(float), levels=[0.5], colors="#38d6ff", linewidths=0.6)
        pct = 100 * float(y.mean())
        ax.set_title("no defect" if pct == 0 else f"defect, {pct:.1f}% of image", fontsize=6, pad=2)
    for row in axs:
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    if not a.ksdd2_only:
        for r, lab in enumerate(("(a) sources", "(b) test crops", "(c) KSDD2")):
            axs[r][0].set_ylabel(lab, fontsize=6.5, labelpad=2)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=250)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"figure written to {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
