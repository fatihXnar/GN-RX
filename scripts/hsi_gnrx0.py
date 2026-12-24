"""Zero-label GN-RX background estimators on the hyperspectral scenes (ABU, San Diego, HYDICE Urban in Data/Real).
Per scene, transductive and without training: the bands are standardized over the scene, and every pixel is scored
by RX against the background of the whole scene, estimated in the ways of GN-RX:
  plain       classical global RX (mean and covariance of all pixels; ridge 0.03 x mean variance)
  robust      the same without the 5% (10%) largest distances
  em          robust (10% trimmed), then one EM step with the weights 1 - P of the untrained GN-RX logit
              log(1 + u) - log 4 (the background estimate of the final model, untrained)
  GN-RX untrained   the final model itself with --steps 0 (features zero; the score of the untrained model)
Metrics per scene: AUROC and AUPRC; the mean over the 15 scenes. Results: <out>.json and <out>.md.

    python scripts/hsi_gnrx0.py --data ../Data/Real --out runs/hsi_gnrx0
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

import train_gnrx as TG
from cnrx.evaluate import auprc, auroc
from cnrx.hsi import scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--out", default="runs/hsi_gnrx0")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    R = {}
    log4 = math.log(4.0)
    for f in scenes(Path(a.data), []):
        key = f"{f.parent.name}/{f.stem}"
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)      # (c, H, W)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        c, H, W = X.shape
        Zn = X.flatten(1).t()[None].to(a.device)                                   # (1, N, c)
        t0 = time.time()
        logit = lambda u: torch.log1p(u) - log4
        u = {"plain": TG.rx_image(Zn, "plain"),
             "robust 5%": TG.rx_image(Zn, "robust", trim=0.95),
             "robust 10%": TG.rx_image(Zn, "robust", trim=0.9),
             "em (10%, 1 step)": TG.rx_image(Zn, "em", logit, trim=0.9, em_steps=1)}
        torch.manual_seed(0)
        net = TG.GNRXNet(c, "gnrx", "em", d=4, trim=0.9, head_mode="center").double().to(a.device).eval()
        with torch.no_grad():
            u["GN-RX untrained"] = net(X[None].to(a.device))
        R[key] = {"bands": c, "pixels": H * W, "anomalous share": float(y.float().mean()), "seconds": time.time() - t0}
        for k, v in u.items():
            s = v.flatten().double().cpu()
            R[key][k] = {"AUROC": auroc(s, y), "AUPRC": auprc(s, y)}
        print(key, c, "bands:", " ".join(f"{k} {R[key][k]['AUROC']:.4f}/{R[key][k]['AUPRC']:.3f}" for k in u), flush=True)
    names = [k for k in next(iter(R.values())) if isinstance(next(iter(R.values()))[k], dict)]
    L = ["# Zero-label GN-RX background estimators on the hyperspectral scenes", "",
         "AUROC / AUPRC per scene; bands standardized over the scene; no training.", "",
         "| Scene | Bands | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key, r in R.items():
        L.append(f"| {key} | {r['bands']} | " + " | ".join(f"{r[n]['AUROC']:.4f} / {r[n]['AUPRC']:.3f}" for n in names) + " |")
    L.append(f"| **Mean ({len(R)} scenes)** | | " + " | ".join(
        f"{np.mean([r[n]['AUROC'] for r in R.values()]):.4f} / {np.mean([r[n]['AUPRC'] for r in R.values()]):.3f}" for n in names) + " |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
