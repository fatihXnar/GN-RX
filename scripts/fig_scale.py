"""Image size and cost of GN-RX (figure of the paper, Results V-D and V-E; 25 Nov 2026: replaces the three small
tables of test size, training size and inference time, so that the paper has fewer tables).

Three panels, values as in the earlier tables of the paper (no new runs):
  (a) test size: pixel AUPRC of GN-RX trained on 64 x 64 crops (12 synthetic materials, five seeds; untrained: one)
      on test crops (64) and whole synthetic images of 128 to 768 pixels scored with one global RX
  (b) training size: pixel AUPRC on whole 768 x 768 synthetic test images for models trained on random crops of the
      same training images (four materials, two seeds; an earlier version of GN-RX without the refinement), with
      the training time and GPU memory per model (240 epochs of the 100 training images, RTX 5090) as labels
  (c) inference time of GN-RX per image (three channels, context switch off, batches of small images on the GPU),
      log-log: RTX 5090, RTX 3080 Ti, one core and 32 threads of a Ryzen 9 7950X
Usage: python scripts/fig_scale.py --out paper/figures/scale.pdf [--png preview.png]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIDES = (64, 128, 256, 384, 768)
TEST_SIZE = {"5% labels": (0.849, 0.827, 0.830, 0.829, 0.826),
             "100% labels": (0.962, 0.949, 0.950, 0.948, 0.946),
             "Untrained": (0.509, 0.485, 0.472, 0.472, 0.468)}
TRAIN_SIZE = {"5% labels": (0.872, 0.907, 0.892, 0.884, 0.874),
              "100% labels": (0.932, 0.952, 0.959, 0.963, 0.961)}
TRAIN_COST = ("3 s, 0.1 GB", "10 s, 0.25 GB", "40 s, 1 GB", "85 s, 2 GB", "280 s, 8 GB")
TIME_MS = {"RTX 5090": (0.017, 0.058, 0.29, 0.72, 1.63),
           "RTX 3080 Ti": (0.042, 0.17, 0.78, 1.53, 4.72),
           "CPU, one core": (1.49, 6.3, 21.6, 48.5, 201),
           "CPU, 32 threads": (0.37, 5.7, 12.5, 24.9, 99)}

ACCENT, DARK, OTHER, INK, MUTED, GRID = "#2a78d6", "#123f73", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {"5% labels": (ACCENT, "-", "o"), "100% labels": (DARK, "-", "s"), "Untrained": (OTHER, "-", "D"),
         "RTX 5090": (ACCENT, "-", "o"), "RTX 3080 Ti": (DARK, "-", "s"),
         "CPU, one core": (OTHER, "-", "D"), "CPU, 32 threads": (OTHER, "--", "^")}


X = range(len(SIDES))      # the five sides at equal spacing (64 to 768 pixels)


def axes_style(ax, xlabel: str, ylabel: str, ticks=None):
    ax.set_xticks(list(X))
    ax.set_xticklabels(ticks or [str(s) for s in SIDES])
    ax.set_xlabel(xlabel, fontsize=7, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=7, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
        ax.spines[s].set_linewidth(0.6)


def lines(ax, data: dict, label_dy: dict):
    """One line per series, labeled at its right end (no legend)."""
    for name, ys in data.items():
        c, ls, mk = STYLE[name]
        ax.plot(list(X), ys, color=c, ls=ls, lw=1.3, marker=mk, ms=3.2, mfc=c, mec="white", mew=0.6, zorder=3)
        ax.annotate(name, (X[-1], ys[-1]), xytext=(5, label_dy.get(name, 0)), textcoords="offset points",
                    fontsize=6.5, color=c if c != OTHER else MUTED, va="center", ha="left")


def figure(out: str, png: str = ""):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.2))
    a, b, c = axs
    lines(a, TEST_SIZE, {})
    axes_style(a, "Test image side (pixels)", "Pixel AUPRC")
    a.set_ylim(0.4, 1.0)
    lines(b, TRAIN_SIZE, {"5% labels": -4, "100% labels": 4})
    axes_style(b, "Training crop side (pixels), training time (s)\nand GPU memory (GB) per model",
               "Pixel AUPRC, 768 px test images",
               [f"{s}\n{t.split(', ')[0][:-2]}\n{t.split(', ')[1][:-3]}" for s, t in zip(SIDES, TRAIN_COST)])
    b.tick_params(axis="x", labelsize=6)
    b.set_ylim(0.86, 0.975)
    lines(c, TIME_MS, {"RTX 5090": -3, "RTX 3080 Ti": 3, "CPU, one core": 3, "CPU, 32 threads": -3})
    axes_style(c, "Image side (pixels)", "Milliseconds per image")
    c.set_yscale("log")
    c.minorticks_off()
    for ax, tag in zip(axs, "abc"):
        ax.set_xlim(-0.3, 5.6)
        ax.text(-0.02, 1.04, f"({tag})", transform=ax.transAxes, fontsize=7.5, color=INK, ha="left", va="bottom")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    if png:
        fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="paper/figures/scale.pdf")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    figure(a.out, a.png)


if __name__ == "__main__":
    main()
