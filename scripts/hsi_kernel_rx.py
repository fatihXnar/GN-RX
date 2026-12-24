"""Zero-label RX family on the hyperspectral scenes (ABU, San Diego, HYDICE Urban in Data/Real): classical RX, the
kernel RX approximations RRX, ORX, NRX and RLR-RX, and the untrained GN-RX, with the time per scene.

Per scene, transductive and without training, as in scripts/hsi_gnrx0.py: the bands are standardized over the
scene, and every detector fits its background to all pixels of the scene and scores the same pixels.
  RX               classical global RX (mean and covariance of all pixels; ridge 0.03 x mean variance)
  RRX              random Fourier features, D = 256, ridge 1e-3 (cnrx.baselines.rrx)
  ORX              orthogonal random features, D = 256, ridge 1e-3 (cnrx.baselines.rrx, orthogonal=True)
  NRX              Nystrom features, 256 landmarks, ridge 1e-3 (cnrx.baselines.nrx)
  RLR-RX           random Fourier features, D = 64, with the adaptive low-rank rule (cnrx.baselines.rlr_rx)
  GN-RX untrained  the final model with no training (10% trimmed background, one EM step; features zero)
  GN-RX untrained, m=2c / m=4c   the same with the input map --rff-map m (z = [orf(x); f], m = 2c or 4c orthogonal
                   random features; mean over the seeds)
All kernels are Gaussian with --scale times the median pairwise distance of the scene as bandwidth (default 1). The randomized
detectors run with --seeds seeds; the table gives the mean over seeds, the JSON every seed.
Metrics per scene: AUROC and AUPRC; the mean over the 15 scenes. Time: seconds per scene on the CPU (--threads).

    python scripts/hsi_kernel_rx.py --data ../Data/Real --out runs/hsi_kernel_rx --seeds 0 1 2 3 4
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

import train_gnrx as TG
import train_packed as TP
from cnrx.baselines import nrx, rlr_rx, rrx
from cnrx.evaluate import auprc, auroc
from cnrx.splits import HSI_DEV, HSI_HELD
from cnrx.hsi import scenes

def detectors(scale: float):
    return {"RRX": lambda x, s: rrx(x, scale=scale, D=256, seed=s),
            "ORX": lambda x, s: rrx(x, scale=scale, D=256, seed=s, orthogonal=True),
            "NRX": lambda x, s: nrx(x, scale=scale, m=256, seed=s),
            "RLR-RX": lambda x, s: rlr_rx(x, scale=scale, D=64, seed=s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--out", default="runs/hsi_kernel_rx")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--scale", type=float, default=1.0, help="kernel bandwidth = scale x median pairwise distance")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: the torch default)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    R = {}
    for f in scenes(Path(a.data), []):
        key = f"{f.parent.name}/{f.stem}"
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)      # (c, H, W)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        c, H, W = X.shape
        r = {"bands": c, "pixels": H * W, "anomalous share": float(y.float().mean())}

        def score(name, fn):
            t0 = time.perf_counter()
            s = fn().flatten().double()
            r[name] = {"AUROC": auroc(s, y), "AUPRC": auprc(s, y), "seconds": time.perf_counter() - t0}

        score("RX", lambda: TG.rx_image(X.flatten(1).t()[None], "plain"))
        for name, fn in detectors(a.scale).items():
            for s in a.seeds:
                score(f"{name} s{s}", lambda fn=fn, s=s: fn(X, s))
            per = [r.pop(f"{name} s{s}") for s in a.seeds]
            r[name] = {k: float(np.mean([p[k] for p in per])) for k in ("AUROC", "AUPRC", "seconds")}
            r[name]["AUROC sd"] = float(np.std([p["AUROC"] for p in per]))
            r[name]["seeds"] = per
        torch.manual_seed(0)
        net = TG.GNRXNet(c, "gnrx", "em", d=4, trim=0.9, head_mode="center").double().eval()
        with torch.no_grad():
            score("GN-RX untrained", lambda: net(X[None]))
        for k in (2, 4):                                 # the input map (--rff-map m = k c)
            per = []
            for sd in a.seeds:
                b = TG.finish_args(TG.build_parser(sets_required=False).parse_args(
                    TG.expand_presets(["--final", "--rff-map", str(k * c)])))
                TP.ARCH.update(width=b.width, d=b.d)
                torch.manual_seed(sd)
                net_m = TG.build(c, b, sd).double().eval()
                with torch.no_grad():
                    score(f"m s{sd}", lambda: net_m(X[None]))
                per.append(r.pop(f"m s{sd}"))
            nm = f"GN-RX untrained, m={k}c"
            r[nm] = {q: float(np.mean([p_[q] for p_ in per])) for q in ("AUROC", "AUPRC", "seconds")}
            r[nm]["seeds"] = per
        R[key] = r
        print(key, c, "bands", H * W, "px:", " ".join(f"{k} {r[k]['AUROC']:.4f}" for k in r if isinstance(r[k], dict)),
              flush=True)
    names = [k for k in next(iter(R.values())) if isinstance(next(iter(R.values()))[k], dict)]
    L = ["# Zero-label RX family on the hyperspectral scenes", "",
         f"AUROC / AUPRC per scene; bands standardized over the scene; no training. Randomized detectors: mean over "
         f"seeds {a.seeds}; kernel bandwidth {a.scale:g} x the median pairwise distance. Time: CPU seconds per scene ({torch.get_num_threads()} threads).", "",
         "| Scene | Bands | Pixels | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
    for key, r in R.items():
        L.append(f"| {key} | {r['bands']} | {r['pixels']} | "
                 + " | ".join(f"{r[n]['AUROC']:.4f} / {r[n]['AUPRC']:.3f}" for n in names) + " |")
    for part, keys in (("development", HSI_DEV), ("held-out", HSI_HELD)):
        rs = [R[k] for k in keys if k in R]
        if rs:
            L.append(f"| Mean, {part} ({len(rs)}) | | | " + " | ".join(
                f"{np.mean([r[n]['AUROC'] for r in rs]):.4f} / {np.mean([r[n]['AUPRC'] for r in rs]):.3f}" for n in names) + " |")
    L.append(f"| **Mean ({len(R)} scenes)** | | | " + " | ".join(
        f"**{np.mean([r[n]['AUROC'] for r in R.values()]):.4f}** / {np.mean([r[n]['AUPRC'] for r in R.values()]):.3f}"
        for n in names) + " |")
    L.append("| Seconds per scene (mean) | | | " + " | ".join(
        f"{np.mean([r[n]['seconds'] for r in R.values()]):.3f}" for n in names) + " |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
