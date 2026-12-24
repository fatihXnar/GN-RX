"""Label-efficiency figure of the paper: pixel AUPRC against the amount of pixel labels.

(a) Synthetic textures (12 materials, 5 seeds; test): share of the training crops with pixel labels, 0 to 100%. At 0%
    only GN-RX scores (untrained, 0.509); a plain network needs labels. The four plain networks (PW tiny/S/L, U-Net L)
    as their range (gray band). Values: Table tab_main of the paper.
(b) KolektorSDD2 (official splits; test): number of defective training images with a mask, N = 0 to 246; the other
    images carry image labels. GN-RX, Bozic et al. and its size-matched version, SuperSimpleNet (published pixel AP,
    ImageNet backbone), and the range of the four plain networks (PW tiny/S/L, U-Net L) at N = 16 and 246. Values:
    Table tab_ksdd2 and the text of Results V-A.
(c) KolektorSDD (optional, --ksdd <json>): N = 0 to 33 training commutators with pixel masks (the split files of
    Bozic et al.), mean over the three folds;
    the JSON holds {"N": [...], "models": {name: [values]}} (written by the KolektorSDD summary).
--no-synthetic (27 Nov 2026; the synthetic textures are internal data, not in the paper): panels KolektorSDD2
and KolektorSDD only, as (a) and (b).
Usage: python scripts/fig_labels.py --out paper/figures/labels.pdf [--ksdd runs/ksdd_summary.json] [--png x.png]
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SYN_X = [0, 5, 10, 25, 100]
SYN = {"GN-RX": [0.509, 0.849, 0.901, 0.938, 0.962],
       "PW tiny": [None, 0.788, 0.850, 0.901, 0.932],
       "PW S": [None, 0.852, 0.897, 0.933, 0.958],
       "PW L": [None, 0.845, 0.916, 0.951, 0.975],
       "U-Net L": [None, 0.782, 0.882, 0.944, 0.975]}
KSDD2_X = [0, 16, 53, 126, 246]
KSDD2 = {"GN-RX": [0.589, 0.620, 0.704, 0.776, 0.815],      # wider context; N >= 53 refinement off
         "Božič et al.": [0.010, 0.452, 0.530, 0.623, 0.675],
         "Božič, size-matched": [0.006, 0.196, 0.281, 0.338, 0.397],
         "SuperSimpleNet": [0.476, 0.591, 0.680, 0.765, 0.813]}
PLAIN_KSDD2 = {16: (0.419, 0.440), 246: (0.641, 0.695)}      # PW tiny / S / L and U-Net L: min and max
ACCENT, OTHER, INK, MUTED, GRID = "#2a78d6", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {"Božič, size-matched": "--", "SuperSimpleNet": ":"}
MARK = {"SuperSimpleNet": "^"}
DISPLAY = {"Božič, size-matched": "Size-matched"}                # the caption names the network


def axes_style(ax, ylim):
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7"); s_ = ax.spines[s]; s_.set_linewidth(0.6)


def series(ax, xs, data, labels_at_end: dict, xpos):
    """Lines in category positions xpos; GN-RX in the accent, the others gray; direct labels at the right end."""
    for name, ys in data.items():
        pts = [(xpos[i], y) for i, y in enumerate(ys) if y is not None]
        c = ACCENT if name == "GN-RX" else OTHER
        z = 4 if name == "GN-RX" else 2
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2.0 if name == "GN-RX" else 1.1,
                ls=STYLE.get(name, "-"), marker=MARK.get(name, "o"), ms=3.6, mfc=c, mec="white", mew=0.6,
                zorder=z, solid_capstyle="round", dash_capstyle="round")
        dy = labels_at_end.get(name, 0)
        ax.annotate(DISPLAY.get(name, name), pts[-1], xytext=(5, dy), textcoords="offset points", fontsize=6.3, va="center",
                    color=INK if name == "GN-RX" else MUTED, fontweight="bold" if name == "GN-RX" else "normal")
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(x) for x in xs])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="paper/figures/labels.pdf")
    ap.add_argument("--ksdd", default="", help="JSON of the KolektorSDD panel (c)")
    ap.add_argument("--png", default="")
    ap.add_argument("--no-synthetic", action="store_true", help="KolektorSDD2 and KolektorSDD panels only")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    syn = not a.no_synthetic
    n = int(syn) + 1 + int(bool(a.ksdd))
    fig, axs = plt.subplots(1, n, figsize=(7.1 if n == 3 else 5.2, 1.95),
                            gridspec_kw={"wspace": 0.72})
    if syn:
        panel_synthetic(axs[0])
    k = int(syn)
    pos = list(range(len(KSDD2_X)))
    for n_, (lo, hi) in PLAIN_KSDD2.items():
        x = pos[KSDD2_X.index(n_)] - 0.18
        axs[k].plot([x, x], [lo, hi], color="#c3c2b7", lw=5, solid_capstyle="butt", zorder=1)
    axs[k].annotate("PW / U-Net", (pos[1] - 0.18, PLAIN_KSDD2[16][0]), xytext=(3, -7), textcoords="offset points",
                    fontsize=6.3, color=MUTED, va="center")     # next to its bar at N = 16; the bar at 246 has the same gray
    series(axs[k], KSDD2_X, KSDD2, {"GN-RX": -5, "Božič et al.": -2, "SuperSimpleNet": 6}, pos)
    axes_style(axs[k], (0.0, 0.85))
    axs[k].set_xlabel("Masked training images (N)", fontsize=7, color=MUTED)
    if not syn:
        axs[k].set_ylabel("Pixel AUPRC (test)", fontsize=7, color=MUTED)
    if a.ksdd:
        d = json.load(open(a.ksdd, encoding="utf-8"))
        pos = list(range(len(d["N"])))
        series(axs[k + 1], d["N"], {k_: v for k_, v in d["models"].items()}, d.get("label_dy", {}), pos)
        axes_style(axs[k + 1], (0.0, 0.85))
        axs[k + 1].set_xlabel("Training commutators with masks (N)", fontsize=7, color=MUTED)
    titles = (["(a) Synthetic textures"] if syn else []) + ["KolektorSDD2", "KolektorSDD"]
    for i, (ax, t) in enumerate(zip(axs, titles)):
        ax.set_title(t if t.startswith("(") else f"({'abc'[i]}) {t}", fontsize=7, color=INK, loc="left", pad=3)
    fig.savefig(a.out, bbox_inches="tight")
    if a.png:
        fig.savefig(a.png, dpi=220, bbox_inches="tight")


def panel_synthetic(ax):
    pos = list(range(len(SYN_X)))
    plain = [v for k, v in SYN.items() if k != "GN-RX"]
    lo = [min(v[i] for v in plain) for i in range(1, len(SYN_X))]
    hi = [max(v[i] for v in plain) for i in range(1, len(SYN_X))]
    ax.fill_between(pos[1:], lo, hi, color="#e1e0d9", lw=0, zorder=1)
    ax.annotate("PW / U-Net\n21k-913k", (pos[-1], lo[-1]), xytext=(5, -8), textcoords="offset points",
                    fontsize=6.3, color=MUTED, va="center")
    series(ax, SYN_X, {"GN-RX": SYN["GN-RX"]}, {"GN-RX": 3}, pos)
    axes_style(ax, (0.45, 1.0))
    ax.set_xlabel("Pixel labels (% of training crops)", fontsize=7, color=MUTED)
    ax.set_ylabel("Pixel AUPRC (test)", fontsize=7, color=MUTED)


if __name__ == "__main__":
    main()
