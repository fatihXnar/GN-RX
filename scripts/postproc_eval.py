"""Map smoothing and seed ensembles of saved GN-RX models. Nothing is trained.

SuperSimpleNet blurs its anomaly map with a Gaussian (sigma 4) before scoring; GN-RX scores its logit map as it is.
This script measures what the same post-processing does to the saved GN-RX models, without changing the model:
  smoothing  the Gaussian blur of the logit map (train_gnrx.smooth_maps: separable, kernel 4 sigma + 1, reflected
             borders; on padded images the mirrored border is read too, the metrics read the real pixels only)
  ensemble   the mean of the logit maps of the seeds of a group (5 seeds: 5 x 19,168 parameters), then the blur
Both are inference only; the image score is the mean of the k = 256 largest values of the processed map (as frozen).
--ens-size M (30 Nov): the ensemble rows are the mean over the subsets of M seeds (e.g. 4 of 5, GN-RX x4 of the paper:
all five subsets), each the mean logit map of its seeds, instead of one ensemble of all seeds.

Two modes, so that the test split is read once with a setting chosen on validation data:
  select  development models (trained on the 80% split of KolektorSDD2, e.g. runs/pp_dev) score the VALIDATION
          images for every sigma of --sigmas. The rule, fixed before any result: sigma* = the sigma with the largest
          mean validation pixel AUPRC of the single models over all groups (ties: the smaller sigma). The ensemble
          is reported on validation too, for information; it has no parameter to choose.
  apply   the final models score the TEST images once with sigma* (--select <json>, or --sigma): per group three
          rows, frozen (single models, no blur), smoothed (single models, sigma*) and ensemble (mean logit map of
          the seeds, then sigma*). sigma* chosen on KolektorSDD2 is applied unchanged to the other data (KolektorSDD,
          MVTec AD): nothing is chosen there.
Metrics (transfer_eval.metrics): pixel AUPRC (all real pixels, original masks), image AP, FPR at 90% and 95% of
the defective images detected, best image F1 and pixel F1. With several targets (the folds of KolektorSDD, the
MVTec AD textures) every target is scored on its own and the rows give the mean over targets, as the paper does.

Paths: --weights is a glob template with {n} (the group, e.g. the split N) and {t} (the target, e.g. the fold);
--target-dir is the folder of the split files (train.pt, validation.pt, test.pt) with {t}.
  python scripts/postproc_eval.py select --target-dir ../Data/Suite/real/KSDD2 \\
      --weights "runs/pp_dev/seg{n}/KSDD2/weights/*.pt" --groups 0 53 246 --sigmas 0 1 2 4 8 --out runs/pp_select.json
  python scripts/postproc_eval.py apply --select runs/pp_select.json --target-dir ../Data/Suite/real_full/KSDD2 \\
      --weights "runs/final_ksdd2/seg{n}/KSDD2/weights/*.pt" --groups 0 16 53 126 246 \\
      --out runs/pp_ksdd2.json
  python scripts/postproc_eval.py apply --select runs/pp_select.json --target-dir ../Data/Suite/real_ksdd/fold{t}/KSDD \\
      --targets 0 1 2 --weights "runs/final_ksdd_32gb/fold{t}/seg{n}/KSDD/weights/*.pt" --groups 0 5 10 15 20 33 \\
      --out runs/pp_ksdd.json
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import statistics as st  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from cnrx.image_metrics import METRICS, metrics  # noqa: E402

K = 256          # the frozen image score: mean of the 256 largest values


def load_split(folder: str, split: str) -> dict:
    """One split file, standardized with the training statistics stored in it (as train_gnrx.load_set)."""
    d = torch.load(Path(folder) / f"{split}.pt", weights_only=False)
    X = d["X"].float()
    X = (X - d["train_mean"].float().view(1, -1, 1, 1)) / d["train_std"].float().view(1, -1, 1, 1)
    vc = bool(d.get("valid_channel", False))
    V = d["X"][:, -1].bool() if vc else torch.ones(X.shape[0], *X.shape[2:], dtype=torch.bool)
    return {"X": X, "Y": d["Y"].bool(), "V": V}


@torch.no_grad()
def logit_maps(net, X: torch.Tensor, device) -> torch.Tensor:
    import train_gnrx as TG
    return TG.predict(net, X, device)[0].float()


@torch.no_grad()
def blur(s: torch.Tensor, sigma: float, device) -> torch.Tensor:
    """train_gnrx.smooth_maps in chunks on the device (the full maps, mirrored border included)."""
    import train_gnrx as TG
    if sigma <= 0:
        return s
    return torch.cat([TG.smooth_maps(s[i:i + 32].to(device), sigma).cpu() for i in range(0, len(s), 32)])


def score(s: torch.Tensor, T: dict) -> dict:
    """The metrics of processed maps s (n, H, W) on the real pixels of target T."""
    import train_gnrx as TG
    v = T["V"]
    si = TG.image_score(s, v, K)
    return metrics(s[v], T["Y"][v], si.float(), T["Y"].flatten(1).any(1))


def mean_rows(rows: list[dict]) -> dict:
    return {k: st.mean(r[k] for r in rows) for k in METRICS}


def ens_subsets(n: int, m: int, max_subsets: int = 10) -> list[tuple]:
    """Subsets of m of n seeds: all of them, or max_subsets drawn with a fixed seed (as ensemble_curve.py)."""
    import itertools
    import random
    subs = list(itertools.combinations(range(n), m))
    if len(subs) > max_subsets:
        subs = sorted(random.Random(0).sample(subs, max_subsets))
    return subs


def files_of(template: str, n: str, t: str) -> list[str]:
    return sorted(glob.glob(template.format(n=n, t=t)))


def evaluate(a, split: str, sigmas: list[float], device) -> dict:
    """{group: {target: {"single": {sigma: [metrics per seed]}, "ensemble": {sigma: metrics}, "models": [...]}}}"""
    import train_gnrx as TG
    out = {}
    for t in a.targets:
        T = load_split(a.target_dir.format(t=t), split)
        for n in a.groups:
            paths = files_of(a.weights, n, t)
            if not paths:
                raise SystemExit(f"no weights for group {n}, target {t}: {a.weights.format(n=n, t=t)}")
            t0 = time.time()
            single = {f"{s:g}": [] for s in sigmas}
            total, keep = None, []
            M = int(getattr(a, "ens_size", 0) or 0)
            for p in paths:
                net = TG.load_weights(p, device)
                s = logit_maps(net, T["X"], device)
                del net
                total = s.clone() if total is None else total.add_(s)
                if 0 < M < len(paths):
                    keep.append(s.half())
                for sg in sigmas:
                    single[f"{sg:g}"].append(score(blur(s, sg, device), T))
                del s
            if 0 < M < len(paths):                       # the mean over subsets of M seeds (as ensemble_curve)
                subs = ens_subsets(len(paths), M, getattr(a, "max_subsets", 10))
                ensemble = {f"{sg:g}": mean_rows([score(blur(torch.stack([keep[i].float() for i in c]).mean(0), sg,
                                                                 device), T) for c in subs]) for sg in sigmas}
                del keep
            else:
                ens = total / len(paths)
                ensemble = {f"{sg:g}": score(blur(ens, sg, device), T) for sg in sigmas}
                del ens
            del total
            out.setdefault(n, {})[t] = {"single": single, "ensemble": ensemble, "models": paths}
            for sg in sigmas:
                m = mean_rows(single[f"{sg:g}"])
                print(f"{split} group {n} target {t} sigma {sg:g}: single {m['pixel AUPRC']:.3f} (image AP "
                      f"{m['image AP']:.3f}), ensemble of {M if 0 < M < len(paths) else len(paths)} "
                      f"{ensemble[f'{sg:g}']['pixel AUPRC']:.3f} "
                      f"(image AP {ensemble[f'{sg:g}']['image AP']:.3f})", flush=True)
            print(f"  ({time.time() - t0:.0f} s)", flush=True)
    return out


def summarize(res: dict, sigmas: list[float]) -> dict:
    """Per group and sigma: single (mean over seeds, then over targets) and ensemble (mean over targets)."""
    S = {}
    for n, by_t in res.items():
        for sg in sigmas:
            k = f"{sg:g}"
            S.setdefault(n, {})[k] = {
                "single": mean_rows([mean_rows(v["single"][k]) for v in by_t.values()]),
                "ensemble": mean_rows([v["ensemble"][k] for v in by_t.values()])}
    return S


def choose(S: dict, sigmas: list[float]) -> float:
    """sigma* of the select rule: the largest mean validation pixel AUPRC of the single models over the groups
    (ties: the smaller sigma)."""
    best, best_v = None, -1.0
    for sg in sorted(sigmas):
        v = st.mean(S[n][f"{sg:g}"]["single"]["pixel AUPRC"] for n in S)
        if v > best_v + 1e-12:
            best, best_v = sg, v
    return best


def table(S: dict, sigmas: list[float], title: str, rows=None) -> str:
    L = [f"# {title}", ""]
    if rows is None:                                   # select: every sigma, single and ensemble
        L += ["| Group | " + " | ".join(f"sigma={s:g} single | sigma={s:g} ens." for s in sigmas) + " |",
              "|---|" + "---|" * (2 * len(sigmas))]
        for n in S:
            L.append(f"| {n} | " + " | ".join(f"{S[n][f'{s:g}']['single']['pixel AUPRC']:.3f} | "
                                               f"{S[n][f'{s:g}']['ensemble']['pixel AUPRC']:.3f}" for s in sigmas) + " |")
        L.append("| mean | " + " | ".join(
            f"{st.mean(S[n][f'{s:g}']['single']['pixel AUPRC'] for n in S):.3f} | "
            f"{st.mean(S[n][f'{s:g}']['ensemble']['pixel AUPRC'] for n in S):.3f}" for s in sigmas) + " |")
        return "\n".join(L) + "\n"
    L += ["| Group | Row | " + " | ".join(METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for n in S:
        for label, (sg, kind) in rows.items():
            m = S[n][f"{sg:g}"][kind]
            L.append(f"| {n} | {label} | " + " | ".join(f"{m[k]:.3f}" for k in METRICS) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["select", "apply"])
    ap.add_argument("--target-dir", required=True, help="folder of the split files; {t}: the target")
    ap.add_argument("--targets", nargs="+", default=["-"], help="folds or materials ({t}); one target: -")
    ap.add_argument("--weights", required=True, help="glob template of the weights; {n}: group, {t}: target")
    ap.add_argument("--groups", nargs="+", default=["-"], help="values of {n} (e.g. the split N)")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0, 1, 2, 4, 8], help="select: the blurs compared")
    ap.add_argument("--select", default="", help="apply: the JSON of select (its sigma*)")
    ap.add_argument("--sigma", type=float, default=None, help="apply: sigma* given directly")
    ap.add_argument("--ens-size", type=int, default=0, help="the ensemble rows: mean over subsets of this many seeds "
                    "(e.g. 4 of 5, as GN-RX x4 in the paper; default: all seeds in one ensemble)")
    ap.add_argument("--max-subsets", type=int, default=10, help="--ens-size: subsets at most (fixed draw)")
    ap.add_argument("--out", required=True, help="JSON; a .md table is written beside it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.mode == "select":
        res = evaluate(a, "validation", a.sigmas, dev)
        S = summarize(res, a.sigmas)
        sig = choose(S, a.sigmas)
        out = {"mode": "select", "split": "validation", "sigmas": a.sigmas, "sigma*": sig,
               "rule": "largest mean validation pixel AUPRC of the single models over the groups (ties: smaller)",
               "summary": S, "results": res, "args": vars(a)}
        md = table(S, a.sigmas, f"Validation pixel AUPRC by blur sigma (select); sigma* = {sig:g}")
    else:
        if a.select:
            sig = float(json.loads(Path(a.select).read_text())["sigma*"])
        elif a.sigma is not None:
            sig = a.sigma
        else:
            raise SystemExit("apply needs --select or --sigma")
        sigmas = [0.0] + ([sig] if sig > 0 else [])
        res = evaluate(a, "test", sigmas, dev)
        S = summarize(res, sigmas)
        rows = {"frozen": (0.0, "single"), f"smoothed (sigma={sig:g})": (sig, "single"),
                f"ensemble + sigma={sig:g}": (sig, "ensemble")}
        out = {"mode": "apply", "split": "test", "sigma*": sig, "summary": S, "results": res, "args": vars(a)}
        md = table(S, sigmas, f"Test, read once: frozen, smoothed (sigma* = {sig:g}), ensemble", rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    Path(a.out).with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
