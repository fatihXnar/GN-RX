"""Ensemble size as a model size: pixel AUPRC and image AP of the mean logit map of M saved seeds.

GN-RX with M models averages the logit maps of M independently trained seeds (M x 19,168 parameters); M = 1 is the
single model. For every group (e.g. the split N) with n saved seeds, every subset of M seeds (M = 1..n; all of them,
or --max-subsets drawn with a fixed seed) is scored, and the row gives the mean, minimum and maximum over the
subsets. With several targets (the folds of KolektorSDD) each target is scored on its own and the row is the mean
over targets of the subset means (min and max: of the per-target means). No blur: the plain mean of the logit maps.

Nothing is trained and nothing is chosen here: M is a size the user picks, like the width of a network. The test
split of these models was read before (the single models and the 5-seed ensemble); this curve reads it again, which
the paper discloses.
  python scripts/ensemble_curve.py --target-dir ../Data/Suite/real_full/KSDD2 \\
      --weights "runs/final_ksdd2/seg{n}/KSDD2/weights/*.pt" --groups 0 16 53 126 246 \\
      --out runs/ens_ksdd2.json
  python scripts/ensemble_curve.py --target-dir ../Data/Suite/real_ksdd/fold{t}/KSDD --targets 0 1 2 \\
      --weights "runs/final_ksdd_32gb/fold{t}/seg{n}/KSDD/weights/*.pt" --groups 0 5 10 15 20 33 \\
      --out runs/ens_ksdd.json
  MVTec AD textures (each texture a target; the rows are means over the five textures), with its measures:
  python scripts/ensemble_curve.py --target-dir ../Data/Suite/real/MVTec_256/{t} --targets carpet grid leather tile wood \\
      --weights "runs/final_mvtec/gnrx/{t}/weights/*.pt" --mvtec --out runs/ens_mvtec.json
  Ten seeds from two runs (two templates), every M of 1, 2, 3, 5, 10 with at most 10 subsets each:
  python scripts/ensemble_curve.py --target-dir ../Data/Suite/real_full/KSDD2 --weights "<run A>/seg{n}/KSDD2/weights/*.pt" \\
      "<run B>/seg{n}/KSDD2/weights/*.pt" --groups 0 16 53 126 246 --sizes 1 2 3 5 10 --max-subsets 10 --out runs/ens10.json
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics as st  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from postproc_eval import files_of, load_split, logit_maps, score  # noqa: E402

SHOWN = ("pixel AUPRC", "image AP", "pixel AUROC", "AUPRO", "image AUROC")   # the last three with --mvtec only


def score_mvtec(s: torch.Tensor, T: dict) -> dict:
    """score plus the MVTec AD measures of the paper (eval_mvtec_metrics.py): pixel AUROC, AUPRO up to FPR 0.3, and
    image AUROC with the image score of every model there (the maximum of the map after a Gaussian blur, sigma 4)."""
    from gnrx.evaluate import auroc
    from eval_mvtec_metrics import aupro, image_scores
    r = score(s, T)
    v, y = T["V"], T["Y"]
    r["pixel AUROC"] = auroc(s[v], y[v])
    r["AUPRO"] = aupro(s.numpy(), y.numpy())
    r["image AUROC"] = auroc(torch.as_tensor(image_scores(s)), y.flatten(1).any(1))
    return r


def subsets(n: int, m: int, cap: int, seed: int = 0) -> list[tuple[int, ...]]:
    """All subsets of size m of range(n), or cap of them drawn without replacement with a fixed seed."""
    allc = list(itertools.combinations(range(n), m))
    if len(allc) <= cap:
        return allc
    return sorted(random.Random(seed + 1000 * m + n).sample(allc, cap))


@torch.no_grad()
def model_maps(path: str, X: torch.Tensor, device, views: int = 1) -> tuple[torch.Tensor, int]:
    """Logit maps (n, H, W) of one saved model and its parameters used at inference: GN-RX (train_gnrx.py
    --save-weights) or a segmentation baseline (train_packed.py: PW, U-Net; per-crop standardized when trained so),
    as train_packed.evaluate scores it."""
    import train_gnrx as TG
    b = torch.load(path, weights_only=False, map_location="cpu")
    if b.get("kind") == "gnrx":
        net = TG.load_weights(path, device)
        if views > 1:                  # flip averaging (flip_select.py, adopted 29 Nov): mean of the flipped views
            from flip_select import view_maps
            return view_maps(lambda Z: logit_maps(net, Z, device), X, views)[views], net.n_parameters()
        return logit_maps(net, X, device), net.n_parameters()
    from gnrx.weights import load_model
    import train_fair as TF
    import train_packed as TP
    m = load_model(path, device)
    Xs = TP.crop_standardize(X) if getattr(m, "crop_std", False) else X
    s = TF.predict(m, Xs, device).float()
    return s.reshape(len(X), *X.shape[2:]), sum(p.numel() for p in m.parameters())


def curve(maps: list[torch.Tensor], T: dict, sizes: list[int], cap: int, scorer=score) -> dict:
    """{M: [metrics of each subset]} for the logit maps of the n seeds of one group on target T."""
    out = {}
    for m in sizes:
        rows = []
        for sub in subsets(len(maps), m, cap):
            ens = maps[sub[0]].clone()
            for i in sub[1:]:
                ens.add_(maps[i])
            rows.append(scorer(ens.div_(m), T))
        out[m] = rows
    return out


def summarize(per_target: dict) -> dict:
    """{M: {metric: {"mean", "min", "max", "subsets"}}} from {target: {M: [rows]}}: mean over targets of the subset
    mean; min and max of the subset values (one target) or of the per-target means (several)."""
    targets = list(per_target)
    sizes = sorted({m for t in targets for m in per_target[t]})
    out = {}
    for m in sizes:
        out[m] = {}
        for k in [k for k in SHOWN if k in per_target[targets[0]][m][0]]:
            means = [st.mean(r[k] for r in per_target[t][m]) for t in targets]
            vals = [r[k] for r in per_target[targets[0]][m]] if len(targets) == 1 else means
            out[m][k] = {"mean": st.mean(means), "min": min(vals), "max": max(vals),
                         "subsets": len(per_target[targets[0]][m])}
    return out


def size_label(m: int, plist: list[int]) -> str:
    """Parameters of an ensemble of m models: m x the size when all models have one size; for models of several
    sizes (mixed widths) the sum when m is all of them, else "mixed" (the subsets differ in size)."""
    if len(set(plist)) <= 1:
        return f"{m * (plist[0] if plist else 0):,}"
    return f"{sum(plist):,}" if m == len(plist) else "mixed"


def table(S: dict, params) -> str:
    """params: one size for every group, or {group: [size of each model]}."""
    keys = [k for k in SHOWN if k in next(iter(next(iter(S.values())).values()))]
    lines = ["| Group | M | Parameters | Subsets | " + " | ".join(f"{k} (mean, min-max)" for k in keys) + " |",
             "|---|---|---|---|" + "---|" * len(keys)]
    for n, by_m in S.items():
        plist = params.get(n, []) if isinstance(params, dict) else [params]
        for m, r in by_m.items():
            cells = " | ".join(f"{r[k]['mean']:.3f} ({r[k]['min']:.3f}-{r[k]['max']:.3f})" for k in keys)
            lines.append(f"| {n} | {m} | {size_label(m, plist)} | {r[keys[0]]['subsets']} | {cells} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target-dir", required=True, help="folder of the split files; {t}: the target")
    ap.add_argument("--targets", nargs="+", default=["-"])
    ap.add_argument("--weights", required=True, nargs="+",
                    help="glob templates ({n}: group, {t}: target); the seeds of all templates, in this order")
    ap.add_argument("--groups", nargs="+", default=["-"])
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="ensemble sizes M (default 1..n)")
    ap.add_argument("--max-subsets", type=int, default=252, help="subsets per M at most (drawn with a fixed seed)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--views", type=int, choices=[1, 2, 4], default=1,
                    help="flip averaging of each GN-RX model: 1, 2 or 4 views (flip_select.py); costs as many passes")
    ap.add_argument("--mvtec", action="store_true", help="also pixel AUROC, AUPRO and image AUROC (MVTec AD measures)")
    ap.add_argument("--out", required=True, help="JSON; a .md table is written beside it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    res, S, params, plists = {}, {}, None, {}
    for n in a.groups:
        per_target = {}
        for t in a.targets:
            paths = [p for w in a.weights for p in files_of(w, n, t)]
            if not paths:
                raise SystemExit(f"no weights for group {n}, target {t}: {[w.format(n=n, t=t) for w in a.weights]}")
            T = load_split(a.target_dir.format(t=t), a.split)
            t0 = time.time()
            maps = []
            for p in paths:
                mp, k = model_maps(p, T["X"], a.device, a.views)
                params = params or k
                if t == a.targets[0]:
                    plists.setdefault(n, []).append(k)
                maps.append(mp)
            sizes = a.sizes or list(range(1, len(maps) + 1))
            sizes = [m for m in sizes if m <= len(maps)]
            per_target[t] = curve(maps, T, sizes, a.max_subsets, score_mvtec if a.mvtec else score)
            res.setdefault(n, {})[t] = {"models": paths, "parameters": plists[n],
                                        "rows": {m: v for m, v in per_target[t].items()}}
            msg = ", ".join(f"M={m} {st.mean(r['pixel AUPRC'] for r in v):.3f}" for m, v in per_target[t].items())
            print(f"{a.split} group {n} target {t}: {msg} ({time.time() - t0:.0f} s)", flush=True)
            del maps, T
        S[n] = summarize(per_target)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"split": a.split, "views": a.views, "parameters per model": params, "parameters": plists, "summary": S, "runs": res,
               "args": vars(a)}, open(out, "w", encoding="utf-8"), indent=1, default=str)
    md = (f"# Ensemble size M ({a.split}; mean logit map of M seeds, no blur"
          + (f"; each model the mean of {a.views} flipped views" if a.views > 1 else "") + ")\n\n") + table(S, plists)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
