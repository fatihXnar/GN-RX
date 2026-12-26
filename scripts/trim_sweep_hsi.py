"""How much to trim. Untrained GN-RX on the 15 hyperspectral scenes, no
training: the robust background (pass 2 trims the largest distances of pass 1, then one EM step) with
  fixed trimmed shares  0%, 1%, 2%, 5%, 10% (the model), 20%
  per-image fences      the share of pixels whose pass-1 log distance lies above Q3 + k IQR (k = 1.5, 3), clipped to
                        [0.5%, 20%] (a data-driven share, no labels)
for the input x (m = 0) and the input map (m = 2c orthogonal random features, seeds 0-4), against classical RX.
AUROC and AUPRC per scene and the mean; the anomalous share of every scene for reference.

    python scripts/trim_sweep_hsi.py --data ../Data/Real --out runs/trim_sweep_hsi --seeds 0 1 2 3 4
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402
import torch  # noqa: E402

import train_gnrx as TG  # noqa: E402
import train_packed as TP  # noqa: E402
from gnrx.evaluate import auprc, auroc  # noqa: E402

FIXED = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)
FENCES = (1.5, 3.0)


def fence_share(u: torch.Tensor, k: float, lo: float = 0.005, hi: float = 0.20) -> float:
    """Share of positions whose log distance lies above Q3 + k IQR, clipped to [lo, hi]."""
    v = torch.log(u.double().clamp(min=1e-12)).flatten()
    q1, q3 = torch.quantile(v, torch.tensor([0.25, 0.75], dtype=torch.float64)).tolist()
    return float(min(hi, max(lo, float((v > q3 + k * (q3 - q1)).double().mean()))))


def net_for(c: int, m: int, seed: int):
    b = TG.finish_args(TG.build_parser(sets_required=False).parse_args(
        TG.expand_presets(["--final"] + (["--rff-map", str(m)] if m else ["--input-map", "rx"]))))
    TP.ARCH.update(width=b.width, d=b.d)
    torch.manual_seed(seed)
    return TG.build(c, b, seed).double().eval()


@torch.no_grad()
def score(net, X: torch.Tensor, keep: float) -> torch.Tensor:
    net.trim = keep
    return net(X[None]).flatten()


@torch.no_grad()
def pass1(net, X: torch.Tensor) -> torch.Tensor:
    """The pass-1 distance of the untrained model on its own RX input (features zero: RX on the input map)."""
    x = net.rx_input(X[None], None)
    Zn = x.flatten(2).transpose(1, 2)
    mu, C = TG.wstats(Zn, torch.ones(Zn.shape[:2], dtype=Zn.dtype))
    return TG.maha(Zn, mu, C)[0]


def scenes(root: Path):
    return sorted(root.rglob("*.mat"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--out", default="runs/trim_sweep_hsi")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    TG.FAST[0] = False                                   # the reference path: per-image trim without the fused code
    R = {}
    for f in scenes(Path(a.data)):
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        c = X.shape[0]
        r = {"bands": c, "anomalous share": float(y.double().mean())}
        s = TG.rx_image(X.flatten(1).t()[None], "plain").flatten()
        r["RX"] = {"AUROC": auroc(s, y), "AUPRC": auprc(s, y)}
        for m, seeds in ((0, [0]), (2 * c, a.seeds)):
            tag = "x" if m == 0 else "map 2c"
            acc = {}
            for sd in seeds:
                net = net_for(c, m, sd)
                u1 = pass1(net, X)
                arms = {f"trim {t:.0%}": t for t in FIXED}
                arms.update({f"fence {k:g}": fence_share(u1, k) for k in FENCES})
                for name, t in arms.items():
                    sc = score(net, X, 1.0 - t)
                    acc.setdefault(name, []).append({"AUROC": auroc(sc, y), "AUPRC": auprc(sc, y), "share": t})
            for name, rows in acc.items():
                r[f"{tag}, {name}"] = {k: float(np.mean([q[k] for q in rows])) for k in ("AUROC", "AUPRC", "share")}
        R[f"{f.parent.name}/{f.stem}"] = r
        print(f.stem, f"{r['anomalous share']:.4f}", " ".join(
            f"{k}:{v['AUROC']:.4f}" for k, v in r.items() if isinstance(v, dict)), flush=True)
    names = [k for k in next(iter(R.values())) if isinstance(next(iter(R.values()))[k], dict)]
    L = ["# Trimmed share of the robust background, untrained GN-RX, 15 hyperspectral scenes (test scenes; analysis)",
         "", "| Arm | mean AUROC | mean AUPRC | mean trimmed share | scenes better than 10% (AUROC) |", "|---|---|---|---|---|"]
    for n in names:
        mA = np.mean([r[n]["AUROC"] for r in R.values()])
        mP = np.mean([r[n]["AUPRC"] for r in R.values()])
        sh = np.mean([r[n].get("share", float("nan")) for r in R.values()])
        base = "x, trim 10%" if n.startswith("x") else "map 2c, trim 10%"
        better = sum(r[n]["AUROC"] > r[base]["AUROC"] + 1e-9 for r in R.values()) if n != "RX" else ""
        L.append(f"| {n} | {mA:.4f} | {mP:.3f} | {sh:.3f} | {better} |")
    L += ["", "| Scene | anomalous share | RX | x 2% | x 10% | x fence 3 | map 2% | map 10% | map fence 3 | fence share (x) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        L.append(f"| {k} | {r['anomalous share']:.4f} | {r['RX']['AUROC']:.4f} | {r['x, trim 2%']['AUROC']:.4f} | "
                 f"{r['x, trim 10%']['AUROC']:.4f} | {r['x, fence 3']['AUROC']:.4f} | {r['map 2c, trim 2%']['AUROC']:.4f} | "
                 f"{r['map 2c, trim 10%']['AUROC']:.4f} | {r['map 2c, fence 3']['AUROC']:.4f} | {r['x, fence 3']['share']:.3f} |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
