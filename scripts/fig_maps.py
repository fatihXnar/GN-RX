"""Qualitative result figure of the paper: score maps of saved models (from export_maps.py; nothing is trained here).

(a) Synthetic textures, 5% pixel labels, seed 0: for each anomaly kind the crop chosen by export_maps.py's fixed rule,
    with the ground truth outlined, the untrained robust RX, GN-RX, and the plain networks PW tiny, S, L and U-Net L.
(b) KolektorSDD2, seed 0: the first three test images with a defect of at least 0.5% of the real pixels and the first
    test image without a defect (export_maps.py), GN-RX with image labels only (N = 0) and with all 246 masks.
    Square crops of the real pixels (232 x 232) centred on the defect (the middle of the image without a defect).
Trained models: the probability sigmoid(logit) on one fixed scale 0..1, so that a clean image stays white. Robust RX
is untrained and its score is not a probability: it is scaled to its own range in each crop (marked in the column
title).
--no-synthetic (27 Nov 2026; the synthetic textures are internal data, not in the paper): the KolektorSDD2 panel
only, without a panel letter.
Usage: python scripts/fig_maps.py --maps runs/app12/maps --out paper/figures/maps.pdf [--png preview.png]
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SYN_COLS = ["robust RX", "GN-RX frozen", "PW tiny", "PW S", "PW L", "U-Net L"]
SYN_TITLES = ["Image", "Robust RX*", "GN-RX", "PW tiny", "PW S", "PW L", "U-Net L"]
KSDD2_COLS = ["GN-RX N=0", "GN-RX N=246"]
KSDD2_TITLES = ["Image", "GN-RX\nN = 0", "GN-RX\nN = 246"]
CROP = 232
EDGE, INK, MUTED = "#eb6834", "#0b0b0b", "#52514e"


def prob(logit: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logit.astype(np.float32), -60, 60)))


def own_range(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - x.min()) / max(float(x.max() - x.min()), 1e-12)


def rgb(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    a = a / 255.0 if a.max() > 1.5 else a
    return np.clip(a.transpose(1, 2, 0), 0, 1)


def crop_box(valid: np.ndarray, mask: np.ndarray) -> tuple[slice, slice]:
    """Square CROP x CROP window inside the real pixels, centred on the defect (or the image middle)."""
    rows, cols = np.where(valid)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = min(CROP, r1 - r0, c1 - c0)
    if mask.any():
        mr, mc = np.where(mask)
        cr, cc = (mr.min() + mr.max()) // 2, (mc.min() + mc.max()) // 2
    else:
        cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
    top = int(np.clip(cr - side // 2, r0, r1 - side))
    left = int(np.clip(cc - side // 2, c0, c1 - side))
    return slice(top, top + side), slice(left, left + side)


def tile(ax, data, cmap=None, mask=None, title=None):
    if cmap is None:
        ax.imshow(data, interpolation="nearest")
    else:
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=EDGE, linewidths=0.6)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color("#c3c2b7")
    if title:
        ax.set_title(title, fontsize=6.5, color=INK, pad=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default="runs/app12/maps", help="export_maps.py output without extension")
    ap.add_argument("--out", default="paper/figures/maps.pdf")
    ap.add_argument("--png", default="")
    ap.add_argument("--no-synthetic", action="store_true", help="the KolektorSDD2 panel only")
    a = ap.parse_args()
    z = np.load(a.maps + ".npz")
    meta = json.load(open(a.maps + ".json", encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    syn, ks = ([] if a.no_synthetic else meta["synthetic"]), meta["ksdd2"]
    if a.no_synthetic:
        fig = plt.figure(figsize=(2.3, 3.0))
        gb = fig.add_gridspec(len(ks), len(KSDD2_TITLES), wspace=0.04, hspace=0.06)
    else:
        fig = plt.figure(figsize=(6.2, 2.75))
        gs = fig.add_gridspec(1, 2, width_ratios=[len(SYN_TITLES), len(KSDD2_TITLES) * 1.0], wspace=0.08)
        ga = gs[0].subgridspec(len(syn), len(SYN_TITLES), wspace=0.04, hspace=0.06)
        gb = gs[1].subgridspec(len(ks), len(KSDD2_TITLES), wspace=0.04, hspace=0.06)
    cmap = plt.get_cmap("Blues")
    for i, e in enumerate(syn):
        p = f"syn_{e['kind']}__"
        m = z[p + "mask"]
        tile(fig.add_subplot(ga[i, 0]), rgb(z[p + "image"]), mask=m, title=SYN_TITLES[0] if i == 0 else None)
        ax0 = fig.axes[-1]
        ax0.set_ylabel(e["kind"], fontsize=6.5, color=MUTED, labelpad=2)
        for j, name in enumerate(SYN_COLS, start=1):
            d = own_range(z[p + name]) if name == "robust RX" else prob(z[p + name])
            tile(fig.add_subplot(ga[i, j]), d, cmap=cmap, mask=m, title=SYN_TITLES[j] if i == 0 else None)
    for i, e in enumerate(ks):
        p = f"ksdd2_{e['test index']}__"
        v, m = z[p + "valid"], z[p + "mask"]
        rs, cs = crop_box(v, m)
        tile(fig.add_subplot(gb[i, 0]), rgb(z[p + "image"])[rs, cs], mask=m[rs, cs],
             title=KSDD2_TITLES[0] if i == 0 else None)
        fig.axes[-1].set_ylabel("defect" if m.any() else "no defect", fontsize=6.5, color=MUTED, labelpad=2)
        for j, name in enumerate(KSDD2_COLS, start=1):
            tile(fig.add_subplot(gb[i, j]), prob(z[p + name])[rs, cs], cmap=cmap, mask=m[rs, cs],
                 title=KSDD2_TITLES[j] if i == 0 else None)
    if not a.no_synthetic:
        fig.text(0.125, 0.985, "(a) Synthetic textures, 5% labels", fontsize=7, color=INK, va="top")
        fig.text(0.672, 0.985, "(b) KolektorSDD2", fontsize=7, color=INK, va="top")
        fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.02)
    else:
        fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.02)
    fig.savefig(a.out, bbox_inches="tight", dpi=300)
    if a.png:
        fig.savefig(a.png, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
