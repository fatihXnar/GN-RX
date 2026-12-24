"""Accuracy against size and computation on KolektorSDD2 (figure of the paper, Results V-A).

Pixel AUPRC on the KolektorSDD2 test split with 16 and with all 246 masked training images, against the parameters
used at inference and the GFLOP of one image, both on log axes. Values (test, mean over seeds or runs):
  GN-RX, Bozic et al. and its size-matched version: Table ksdd2 of the paper (runs/final_ksdd2*,
      runs/bozic_ksdd2_eval3.json, runs/bozic_small_ksdd2_eval3.json); GFLOP: Table ksdd2_cost
  PW tiny / S / L, U-Net L: runs/pw_ksdd2_12gb, runs/pw_ksdd2_32gb (pw_ksdd2.py); GFLOP at 248 x 672 with
      torch.utils.flop_counter (as time_ksdd2.py counts GN-RX)
  SuperSimpleNet: published pixel AP (its paper, KolektorSDD2 mixed supervision), GFLOP our count at 232 x 640;
      ImageNet-pretrained backbone, shown with its own marker
Usage: python scripts/fig_size.py --out paper/figures/size_accuracy.pdf [--png preview.png]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# name: (parameters, GFLOP, pixel AUPRC with 16 masks, with 246 masks, pretrained backbone)
MODELS = {
    "GN-RX": (19_168, 1.76, 0.620, 0.815, False),          # wider context; 246 masks: refinement off (18,659)
    "Božič et al.": (15_638_813, 96.0, 0.452, 0.675, False),
    "Božič, size-matched": (19_007, 0.13, 0.196, 0.397, False),
    "PW tiny": (20_557, 0.71, 0.419, 0.666, False),
    "PW S": (76_369, 1.55, 0.438, 0.695, False),
    "PW L": (904_069, 13.71, 0.440, 0.651, False),
    "U-Net L": (912_627, 22.23, 0.421, 0.641, False),
    "SuperSimpleNet": (33_700_000, 220.0, 0.591, 0.813, True),
}
ACCENT, OTHER, INK, MUTED, GRID = "#2a78d6", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"
# label offsets in points (dx, dy) at the 246-mask marker, per panel, chosen so that no two labels collide
OFFSETS = {
    0: {"GN-RX": (5, 2), "Božič et al.": (-5, 5), "Božič, size-matched": (5, -2), "PW tiny": (4, 1),
        "PW S": (5, 2), "PW L": (-5, 5), "U-Net L": (5, -8), "SuperSimpleNet": (-5, 4)},
    1: {"GN-RX": (5, 3), "Božič et al.": (-5, 5), "Božič, size-matched": (5, -2), "PW tiny": (-6, 0),
        "PW S": (-6, 4), "PW L": (-5, 5), "U-Net L": (5, -8), "SuperSimpleNet": (-5, 4)},
}
RIGHT_ALIGNED = {0: {"Božič et al.", "PW L", "SuperSimpleNet"},
                 1: {"Božič et al.", "PW L", "SuperSimpleNet", "PW tiny", "PW S"}}


def panel(ax, k: int, xlabel: str):
    for name, v in MODELS.items():
        x, y16, y246, pre = v[k], v[2], v[3], v[4]
        c = ACCENT if name == "GN-RX" else OTHER
        mk = "^" if pre else "o"
        z = 3 if name == "GN-RX" else 2
        ax.plot([x, x], [y16, y246], color=c, lw=1.0, zorder=z, solid_capstyle="round")
        ax.scatter([x], [y16], s=22, marker=mk, facecolor="white", edgecolor=c, linewidth=1.2, zorder=z + 1)
        ax.scatter([x], [y246], s=26, marker=mk, facecolor=c, edgecolor="white", linewidth=0.8, zorder=z + 1)
        dx, dy = OFFSETS[k][name]
        ax.annotate(name, (x, y246), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    color=INK if name == "GN-RX" else MUTED, ha="right" if name in RIGHT_ALIGNED[k] else "left",
                    va="center", fontweight="bold" if name == "GN-RX" else "normal")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=7, color=MUTED)
    ax.set_ylim(0.15, 0.85)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
        ax.spines[s].set_linewidth(0.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="paper/figures/size_accuracy.pdf")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.25), sharey=True)
    panel(axs[0], 0, "Parameters at inference (log scale)")
    panel(axs[1], 1, "GFLOP per image (log scale)")
    axs[0].set_xlim(8e3, 1.2e8)
    axs[1].set_xlim(0.06, 700)
    axs[0].set_ylabel("Pixel AUPRC (test)", fontsize=7, color=MUTED)
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.text(0.0, 1.02, t, transform=ax.transAxes, fontsize=7, color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=OTHER, markeredgecolor=OTHER, ms=4.5,
                    label="246 masks"),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=OTHER, ms=4.5,
                    label="16 masks"),
         plt.Line2D([], [], marker="^", ls="", markerfacecolor=OTHER, markeredgecolor=OTHER, ms=4.5,
                    label="ImageNet backbone (published)")]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    fig.savefig(a.out, bbox_inches="tight")
    if a.png:
        fig.savefig(a.png, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
