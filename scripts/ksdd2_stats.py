"""Statistics of the KolektorSDD2 results (30 Nov 2026): GN-RX against each baseline per number of masks N.

Units: the test value (pixel AUPRC, image AP) of one trained model on the official test split. GN-RX has five seeds per
N (the final models of Table tab:ksdd2(a)), the network of Bozic et al. and its size-matched version three runs per N
(their code fixes no seed). KolektorSDD2 has one split, so there is no stratum (unlike ksdd_stats.py, by fold):
  difference  mean GN-RX - mean baseline
  p-value     exact two-sided permutation test of that difference over all C(n_g + n_b, n_b) relabelings of the runs
              (5 + 3 runs: 56 relabelings; the smallest possible p is 1/56 = 0.018, or 2/56 = 0.036 when the mirror
              split, GN-RX on the five lowest runs, gives as large a difference)
  95% CI      bootstrap of the difference (runs resampled with replacement within each model)
  runs ahead  GN-RX seeds above the best baseline run
SuperSimpleNet is quoted from its paper (one value per N, no runs), so it gets a one-sample test instead: the exact
sign-flip test of the five GN-RX seeds about the published value (2^5 = 32 sign patterns; smallest two-sided p 2/32 =
0.0625, so five seeds can never give p < 0.05 against a single number), the bootstrap CI of the GN-RX mean minus the
published value, and the number of seeds above it.
SuperSimpleNet retrained with our metric (train_ssn_ksdd2.py + eval_ssn_ksdd2.py; --ssn, 1 Dec): the runs of every given
eval JSON are pooled per N and compared like the network of Bozic et al. (5 + 3 runs: smallest p 1/56; 5 + 1: 1/6).
Inputs (default paths as on the laptop, Code/runs):
  GN-RX  N=0, 16: from_32gb_29nov/Code_s91/wide_final/seg<N>/KSDD2/results_s*.json
         N=53, 126, 246: s109_32gb/fin/seg<N>/results_s*.json (without the refinement)
  Bozic  bozic_ksdd2_eval3.json, size-matched bozic_small_ksdd2_eval3.json (eval_bozic_ksdd2.py; runs N_<n>[_r<k>])
Writes <out>.json and <out>.md, and with --tex a sentence-ready summary (<out>_sentences.txt).
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
from pathlib import Path

import numpy as np

SPLITS = (0, 16, 53, 126, 246)
METRICS = {"pixel AUPRC": ("AUPRC", "pixel AUPRC"), "image AP": ("image AP", "image AP")}
SSN = {"pixel AUPRC": {0: 0.476, 16: 0.591, 53: 0.680, 126: 0.765, 246: 0.813},   # published pixel AP
       "image AP": {0: 0.972, 16: 0.973, 53: 0.977, 126: 0.974, 246: 0.978}}
GNRX_DEFAULT = {0: "from_32gb_29nov/Code_s91/wide_final/seg0/KSDD2/results_s*.json",
                16: "from_32gb_29nov/Code_s91/wide_final/seg16/KSDD2/results_s*.json",
                53: "s109_32gb/fin/seg53/results_s*.json",
                126: "s109_32gb/fin/seg126/results_s*.json",
                246: "s109_32gb/fin/seg246/results_s*.json"}


def model_entry(d: dict) -> dict:
    """The single model entry of a results_s<seed>.json of train_gnrx.py (the dict with an 'AUPRC')."""
    ks = [k for k, v in d.items() if isinstance(v, dict) and "AUPRC" in v]
    if len(ks) != 1:
        raise ValueError(f"expected one model entry, found {len(ks)}")
    return d[ks[0]]


def gnrx(root: Path, pats: dict) -> dict:
    """{metric: {N: [values per seed]}}."""
    out = {m: {} for m in METRICS}
    for n, pat in pats.items():
        for p in sorted(glob.glob(str(root / pat))):
            e = model_entry(json.loads(Path(p).read_text()))
            for m, (key, _) in METRICS.items():
                out[m].setdefault(n, []).append(float(e[key]))
    return out


def bozic(path: Path | list) -> dict:
    """{metric: {N: [values per run]}} from eval_bozic_ksdd2.py or eval_ssn_ksdd2.py (runs N_<n>, N_<n>_r<k>); a list
    of files is pooled (a run name repeated across files counts once, from the first file)."""
    out, seen = {m: {} for m in METRICS}, set()
    for path in ([path] if isinstance(path, Path) else [Path(p) for p in path]):
        if not path.exists():
            continue
        for run, r in json.loads(path.read_text()).items():
            if run in seen or not isinstance(r, dict) or METRICS["pixel AUPRC"][1] not in r:
                continue
            seen.add(run)
            n = int(run.split("_")[1])
            for m, (_, key) in METRICS.items():
                out[m].setdefault(n, []).append(float(r[key]))
    return out


def perm_p(a: list, b: list) -> float:
    """Exact two-sided permutation p of mean(a) - mean(b) over all relabelings of the pooled runs."""
    v, na = np.array(a + b, dtype=float), len(a)
    obs = abs(np.mean(a) - np.mean(b))
    d = []
    for c in itertools.combinations(range(len(v)), na):
        m = np.zeros(len(v), bool)
        m[list(c)] = True
        d.append(abs(v[m].mean() - v[~m].mean()))
    return float(np.mean(np.array(d) >= obs - 1e-12))


def signflip_p(a: list, c: float) -> float:
    """Exact two-sided sign-flip p of mean(a) - c (one sample against a published value)."""
    x = np.array(a, dtype=float) - c
    obs = abs(x.mean())
    s = np.array(list(itertools.product((1.0, -1.0), repeat=len(x))))
    return float(np.mean(np.abs((s * x).mean(1)) >= obs - 1e-12))


def boot_ci(a: list, b: list | None = None, c: float = 0.0, n: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    a_ = np.array(a, dtype=float)
    ds = rng.choice(a_, (n, len(a_))).mean(1)
    if b is not None:
        b_ = np.array(b, dtype=float)
        ds = ds - rng.choice(b_, (n, len(b_))).mean(1)
    else:
        ds = ds - c
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def compare(g: list, b: list) -> dict:
    lo, hi = boot_ci(g, b)
    return {"runs": [len(g), len(b)], "GN-RX": float(np.mean(g)), "baseline": float(np.mean(b)),
            "difference": float(np.mean(g) - np.mean(b)), "ci95": [lo, hi], "p": perm_p(g, b),
            "min p": 1 / len(list(itertools.combinations(range(len(g) + len(b)), len(g)))),
            "GN-RX runs above every baseline run": int(sum(x > max(b) for x in g)),
            "GN-RX runs below every baseline run": int(sum(x < min(b) for x in g))}


def compare_published(g: list, c: float) -> dict:
    lo, hi = boot_ci(g, c=c)
    return {"runs": [len(g), 0], "GN-RX": float(np.mean(g)), "baseline": c, "difference": float(np.mean(g) - c),
            "ci95": [lo, hi], "p": signflip_p(g, c), "min p": 2 / 2 ** len(g),
            "GN-RX runs above every baseline run": int(sum(x > c for x in g)),
            "GN-RX runs below every baseline run": int(sum(x < c for x in g))}


def run(G: dict, B: dict) -> tuple[dict, list]:
    R = {}
    L = ["# KolektorSDD2: GN-RX against the baselines (test, official split)", "",
         "Difference = mean GN-RX - mean baseline; 95% CI: bootstrap; p: exact two-sided permutation test of the runs "
         "(SuperSimpleNet, published: exact sign-flip test of the GN-RX seeds about the published value); "
         "above / below: GN-RX seeds above every / below every baseline run.", ""]
    for m in METRICS:
        L += [f"## {m}", "", "| Baseline | N | Runs (GN-RX / base) | GN-RX | Baseline | Difference | 95% CI | p | min p "
              "| Seeds above / below |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, bd in list(B.items()) + [("SuperSimpleNet (published)", None)]:
            for n in SPLITS:
                g = G[m].get(n, [])
                if not g:
                    continue
                if bd is None:
                    r = compare_published(g, SSN[m][n])
                elif bd[m].get(n):
                    r = compare(g, bd[m][n])
                else:
                    continue
                R.setdefault(m, {}).setdefault(name, {})[n] = r
                L.append(f"| {name} | {n} | {r['runs'][0]} / {r['runs'][1] or 'published'} | {r['GN-RX']:.3f} | "
                         f"{r['baseline']:.3f} | {r['difference']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
                         f"{r['p']:.4f} | {r['min p']:.4f} | {r['GN-RX runs above every baseline run']} / "
                         f"{r['GN-RX runs below every baseline run']} |")
        L.append("")
    return R, L


def sentences(R: dict) -> list:
    """Plain-text summaries for the caption and the text (numbers only; the wording is decided in the paper)."""
    out = []
    for m in METRICS:
        for name, rows in R.get(m, {}).items():
            ps = [r["p"] for r in rows.values()]
            ahead = sum(r["difference"] > 0 for r in rows.values())
            out.append(f"{m}, GN-RX vs {name}: ahead at {ahead}/{len(rows)} N; p from {min(ps):.3f} to {max(ps):.3f}; "
                       f"differences " + ", ".join(f"N={n}: {r['difference']:+.3f}" for n, r in rows.items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="runs", help="folder the GN-RX patterns are relative to")
    ap.add_argument("--gnrx", nargs="*", default=[], help="override N=<glob> (relative to --root)")
    ap.add_argument("--bozic", default="runs/bozic_ksdd2_eval3.json")
    ap.add_argument("--small", default="runs/bozic_small_ksdd2_eval3.json")
    ap.add_argument("--ssn", nargs="*", default=[], help="eval_ssn_ksdd2.py JSON files of the retrained SuperSimpleNet")
    ap.add_argument("--out", default="runs/ksdd2_stats")
    a = ap.parse_args()
    pats = dict(GNRX_DEFAULT)
    for s in a.gnrx:
        n, p = s.split("=", 1)
        pats[int(n)] = p
    G = gnrx(Path(a.root), pats)
    B = {"Božič et al.": bozic(Path(a.bozic)), "Božič, size-matched": bozic(Path(a.small))}
    if a.ssn:
        B["SuperSimpleNet, retrained"] = bozic(a.ssn)
    R, L = run(G, B)
    L += ["## Summary", ""] + [f"- {s}" for s in sentences(R)] + [""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    Path(a.out + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
