"""Statistics of the KolektorSDD results (second real data set, 24 Nov 2026): GN-RX against each baseline per N.

Units: the test value (pixel AUPRC, image AP) of one trained model on one fold of Bozic et al. GN-RX has five seeds per
fold, the network of Bozic et al. and its size-matched version three runs per fold (their code fixes no seed), PW S and
PW tiny three seeds per fold. Folds differ in difficulty, so every test is stratified by fold:
  difference  mean over the folds of (mean GN-RX - mean baseline) within the fold
  p-value     exact stratified permutation test of that difference: the model labels are permuted within each fold
              (all C(n_g + n_b, n_b)^3 relabelings over the three folds; two-sided)
  95% CI      stratified bootstrap of the difference (runs resampled with replacement within each fold and model)
  folds       number of folds in which GN-RX's mean is higher
Inputs (default paths as copied to the laptop):
  --gnrx    runs/final_ksdd_32gb/fold<f>/table.json      (ksdd2_final.py --material KSDD)
  --bozic   runs/bozic_ksdd_eval.json, --small runs/bozic_small_ksdd_eval.json   (eval_bozic_ksdd.py)
  --pw      runs/pw_ksdd_32gb/fold<f>/seg<N>/KSDD/results_s<seed>.json   (pw_ksdd2.py --material KSDD)
Writes <out>.json and <out>.md, and with --fig-json the per-N means for fig_labels.py --ksdd.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from pathlib import Path

import numpy as np

FOLDS = (0, 1, 2)
SPLITS = (0, 5, 10, 15, 20, 33)
METRICS = {"pixel AUPRC": ("pixel AUPRC", "AUPRC"), "image AP": ("image AP", "image AP (top256)")}


def gnrx(root: Path) -> dict:
    """{metric: {N: {fold: [values per seed]}}} from the per-fold tables of ksdd2_final.py."""
    out = {m: {} for m in METRICS}
    for f in FOLDS:
        p = root / f"fold{f}" / "table.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())["splits"]
        for n, r in t.items():
            for m in METRICS:
                out[m].setdefault(int(n), {})[f] = list(r[m])
    return out


def bozic(path: Path) -> dict:
    """{metric: {N: {fold: [values per run]}}} from eval_bozic_ksdd.py (runs N_<n>_r<k>, keys 'fold <f>')."""
    out = {m: {} for m in METRICS}
    if not path.exists():
        return out
    for run, r in json.loads(path.read_text()).items():
        n = int(run.split("_")[1])
        for f in FOLDS:
            if f"fold {f}" not in r:
                continue
            for m in METRICS:
                out[m].setdefault(n, {}).setdefault(f, []).append(r[f"fold {f}"][m])
    return out


def plain(root: Path, name: str) -> dict:
    """{metric: {N: {fold: [values per seed]}}} of one plain network from pw_ksdd2.py results."""
    out = {m: {} for m in METRICS}
    for p in sorted(root.glob("fold*/seg*/KSDD/results_s*.json")):
        f, n = int(p.parts[-4][4:]), int(p.parts[-3][3:])
        for k, v in json.loads(p.read_text()).items():
            if isinstance(v, dict) and k.split(":")[-1].strip().startswith(name + " N="):
                for m, (_, key) in METRICS.items():
                    out[m].setdefault(n, {}).setdefault(f, []).append(v[key])
    return out


def diff(a: dict, b: dict) -> float:
    return float(np.mean([np.mean(a[f]) - np.mean(b[f]) for f in a]))


def perm_p(a: dict, b: dict) -> float:
    """Exact two-sided stratified permutation p of diff(a, b): for each fold the differences of all relabelings, then
    every combination over the folds (outer sum; 56^3 = 175,616 for 5 + 3 runs in each of three folds)."""
    obs = abs(diff(a, b))
    dist = np.zeros(1)
    for f in a:
        v, na = np.array(a[f] + b[f], dtype=float), len(a[f])
        d = []
        for c in itertools.combinations(range(len(v)), na):
            m = np.zeros(len(v), bool)
            m[list(c)] = True
            d.append(v[m].mean() - v[~m].mean())
        dist = np.add.outer(dist, np.array(d)).ravel()
    dist /= len(a)
    return float(np.mean(np.abs(dist) >= obs - 1e-12))


def boot_ci(a: dict, b: dict, n: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    ds = []
    for _ in range(n):
        ds.append(np.mean([rng.choice(a[f], len(a[f])).mean() - rng.choice(b[f], len(b[f])).mean() for f in a]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def compare(g: dict, b: dict) -> dict:
    folds = [f for f in FOLDS if f in g and f in b and len(g[f]) and len(b[f])]
    a_, b_ = {f: g[f] for f in folds}, {f: b[f] for f in folds}
    lo, hi = boot_ci(a_, b_)
    return {"folds": len(folds), "runs": [sum(len(a_[f]) for f in folds), sum(len(b_[f]) for f in folds)],
            "GN-RX": float(np.mean([np.mean(a_[f]) for f in folds])),
            "baseline": float(np.mean([np.mean(b_[f]) for f in folds])),
            "difference": diff(a_, b_), "ci95": [lo, hi], "p": perm_p(a_, b_),
            "folds GN-RX higher": int(sum(np.mean(a_[f]) > np.mean(b_[f]) for f in folds))}


def fold_mean(d: dict) -> float | None:
    return float(np.mean([np.mean(v) for v in d.values()])) if d else None


def blur_means(path: str) -> dict:
    """{N: (pixel AUPRC, image AP)} of the blurred single models (postproc_eval.py apply, KolektorSDD folds: the mean
    over the folds of the mean over the seeds) at its sigma*."""
    d = json.loads(Path(path).read_text())
    k = f"{float(d['sigma*']):g}"
    return {int(n): (v[k]["single"]["pixel AUPRC"], v[k]["single"]["image AP"]) for n, v in d["summary"].items()}


def tex_table(G: dict, B: dict, blur: dict | None = None, sigma: float = 8) -> str:
    """Panel (b) of Table tab:ksdd2 of the paper (25 Nov: KolektorSDD2 and KolektorSDD in one table; the caption is in
    the paper): the tabular of the means over the three folds (pixel AUPRC, image AP) per N. blur: {N: (pixel AUPRC,
    image AP)} of the same GN-RX models with the blurred map (postproc_eval.py; two columns after GN-RX, not part of
    the bold comparison)."""
    cols = [("GN-RX", G, True), ("Božič et al.", B["Božič et al."], True),
            ("Božič, size-matched", B["Božič, size-matched"], True), ("PW S", B["PW S"], False),
            ("PW tiny", B["PW tiny"], False)]
    nb = 2 if blur else 0
    g = 2 + nb
    L = ["\\begin{tabular}{@{}l" + "c" * (8 + nb) + "@{}}", "\\toprule",
         f"& \\multicolumn{{{g}}}{{c}}{{GN-RX}} & \\multicolumn{{4}}{{c}}{{Bo\\v{{z}}i\\v{{c}} et al.~\\cite{{Bozic2021COMIND}}}} & "
         "\\multicolumn{1}{c}{PW S} & \\multicolumn{1}{c}{PW tiny} \\\\",
         f"\\cmidrule(lr){{2-{1 + g}}}\\cmidrule(lr){{{2 + g}-{5 + g}}}\\cmidrule(lr){{{6 + g}-{6 + g}}}\\cmidrule(l){{{7 + g}-{7 + g}}}",
         "& \\multicolumn{2}{c}{19,024 parameters} & "
         + (f"\\multicolumn{{2}}{{c}}{{Blur $\\sigma={sigma:g}$}} & " if blur else "")
         + "\\multicolumn{2}{c}{Retrained, 15.6M} & \\multicolumn{2}{c}{Size-matched, 18,957} & 76k & 21k \\\\",
         "\\cmidrule(lr){2-3}" + ("\\cmidrule(lr){4-5}" if blur else "")
         + f"\\cmidrule(lr){{{2 + g}-{3 + g}}}\\cmidrule(lr){{{4 + g}-{5 + g}}}\\cmidrule(lr){{{6 + g}-{6 + g}}}\\cmidrule(l){{{7 + g}-{7 + g}}}",
         "$N$ & Pixel AUPRC & Image AP & " + ("Pixel AUPRC & Image AP & " if blur else "")
         + "Pixel AUPRC & Image AP & Pixel AUPRC & Image AP & Pixel AUPRC & Pixel AUPRC \\\\",
         "\\midrule"]
    for n in SPLITS:
        px = [fold_mean(d["pixel AUPRC"].get(n, {})) for _, d, _ in cols]
        ap = [fold_mean(d["image AP"].get(n, {})) if img else None for _, d, img in cols]
        bpx = max(v for v in px if v is not None)
        bap = max(v for v in ap if v is not None)
        cells = []
        for k, ((name, _, img), x, y) in enumerate(zip(cols, px, ap)):
            fx = "--" if x is None else (f"\\textbf{{{x:.3f}}}" if round(x, 3) == round(bpx, 3) else f"{x:.3f}")
            cells.append(fx)
            if img:
                cells.append("--" if y is None else (f"\\textbf{{{y:.3f}}}" if round(y, 3) == round(bap, 3) else f"{y:.3f}"))
            if k == 0 and blur:
                b = blur.get(n)
                cells += ["--", "--"] if b is None else [f"{b[0]:.3f}", f"{b[1]:.3f}"]
        L.append(f"{n} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gnrx", default="runs/final_ksdd_32gb")
    ap.add_argument("--bozic", default="runs/bozic_ksdd_eval.json")
    ap.add_argument("--small", default="runs/bozic_small_ksdd_eval.json")
    ap.add_argument("--pw", default="runs/pw_ksdd_32gb")
    ap.add_argument("--out", default="runs/ksdd_stats")
    ap.add_argument("--fig-json", default="", help="also write the per-N means for fig_labels.py --ksdd")
    ap.add_argument("--tex", default="", help="also write the table of the paper (tables/tab_ksdd.tex)")
    ap.add_argument("--blur-json", default="", help="--tex: postproc_eval.py apply results of the same models "
                    "(runs/pp_12gb/pp_ksdd.json) for the two blur columns")
    a = ap.parse_args()
    G = gnrx(Path(a.gnrx))
    B = {"Božič et al.": bozic(Path(a.bozic)), "Božič, size-matched": bozic(Path(a.small)),
         "PW S": plain(Path(a.pw), "PW S"), "PW tiny": plain(Path(a.pw), "PW tiny")}
    R, L = {}, ["# KolektorSDD: GN-RX against the baselines (test; stratified by the three folds of Bozic et al.)", "",
                "Difference = mean over folds of (GN-RX - baseline); 95% CI: stratified bootstrap; p: exact stratified "
                "permutation test (two-sided); folds: folds with GN-RX ahead.", ""]
    for m in METRICS:
        L += [f"## {m}", "", "| Baseline | N | Folds | Runs (GN-RX / base) | GN-RX | Baseline | Difference | 95% CI | p "
              "| Folds ahead |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, bd in B.items():
            for n in SPLITS:
                if n not in G[m] or n not in bd[m]:
                    continue
                r = compare(G[m][n], bd[m][n])
                if not r["folds"]:
                    continue
                R.setdefault(m, {}).setdefault(name, {})[n] = r
                L.append(f"| {name} | {n} | {r['folds']} | {r['runs'][0]} / {r['runs'][1]} | {r['GN-RX']:.3f} | "
                         f"{r['baseline']:.3f} | {r['difference']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
                         f"{r['p']:.4f} | {r['folds GN-RX higher']}/{r['folds']} |")
        L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(R, indent=1))
    Path(a.out + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.tex:
        bl = blur_means(a.blur_json) if a.blur_json else None
        sg = float(json.loads(Path(a.blur_json).read_text())["sigma*"]) if a.blur_json else 8
        Path(a.tex).write_text(tex_table(G, B, bl, sg), encoding="utf-8")
    if a.fig_json:
        px = "pixel AUPRC"
        models = {"GN-RX": [st.mean(st.mean(v) for v in G[px][n].values()) if n in G[px] else None for n in SPLITS]}
        for name in ("Božič et al.", "Božič, size-matched", "PW S", "PW tiny"):
            d = B[name][px]
            models[name] = [st.mean(st.mean(v) for v in d[n].values()) if n in d else None for n in SPLITS]
        Path(a.fig_json).write_text(json.dumps({"N": list(SPLITS), "models": models}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
