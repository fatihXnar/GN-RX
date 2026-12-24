"""GN-RX trained without labels on hyperspectral scenes (ABU, San Diego, HYDICE Urban in Data/Real), with SPECTRAL
simulated anomalies. Transductive, the usual protocol of hyperspectral anomaly detection: every scene trains its own
model on crops of itself (no labels; its real anomalies are in the crops, unlabeled) and the model scores the whole
scene in one pass.

Spectral simulated anomalies (the DRAEM blend of train_gnrx.py --sa, with spectra instead of RGB textures):
  mask      1 to 3 small ellipses (semi-axes 0.5 to 4 pixels, random orientation) in the crop: the targets of these
            scenes are a few to a few dozen pixels
  spectrum  the raw spectrum of a random pixel of the scene, multiplied by exp(g(lambda)) with g a smooth random curve
            over the bands (4 cosines, amplitude 0.05 to 0.5) and by a brightness factor (0.6 to 1.6), then standardized
            like the scene; the same spectrum over the whole mask
  blend     x (1 - m) + m ((1 - beta) s + beta x), beta in [0, 0.7): sub-pixel targets (abundance 0.3 to 1)
The bank holds the spectra as (n, c, 1, 1), which train_gnrx.train broadcasts over the masks.
Real anomalies in the training crops: the scene's own targets are in the crops, and the pixel loss would call them
normal, so the model would learn to suppress exactly them (seen on San Diego: AUROC 0.98 untrained, 0.03-0.09 after
100-400 steps). As in the trimmed background of RX, the --ignore share (default 10%, the trimming share of the model) of the scene's pixels with the
largest robust RX distance (10% trimmed, the untrained start) is not taken as normal in the pixel loss
(train_gnrx.train(ignore=...)); the simulated anomalies placed over them are still positives.
Everything else is train_gnrx.train with the given model options (default: the final model), on --crop pixel crops
of the scene (default 48; the scenes are 80 to 150 pixels on a side).

Scores per scene: AUROC and AUPRC of the trained model, and of the untrained one (the same seed) for reference.
Development / held-out scenes: cnrx/splits.py (--part dev | held | all).

    python scripts/hsi_gnrx_train.py --data ../Data/Real --out runs/hsi_train --part dev --seeds 0 1 2 [model options]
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
from cnrx.splits import HSI_DEV, HSI_HELD
from cnrx.hsi import scenes


def spectral_bank(R: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, size: int, n: int, seed: int):
    """Masks (n, size, size) bool, spectra (n, c, 1, 1) in the standardized space times 255 (train_gnrx.train divides
    by 255 and standardizes with zero mean and unit std), beta (n,). R: raw pixels (N, c)."""
    g = torch.Generator().manual_seed(seed)
    N, c = R.shape
    t = torch.linspace(0, 1, c, dtype=torch.float64)
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64),
                            indexing="ij")
    M, S, B = [], [], []
    while len(M) < n:
        m = torch.zeros(size, size, dtype=torch.bool)
        for _ in range(int(torch.randint(1, 4, (), generator=g))):
            cy, cx = (torch.rand(2, generator=g, dtype=torch.float64) * (size - 1)).tolist()
            ra, rb = (0.5 + 3.5 * torch.rand(2, generator=g, dtype=torch.float64)).tolist()
            th = float(torch.rand((), generator=g, dtype=torch.float64)) * math.pi
            u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
            v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
            m |= (u / ra) ** 2 + (v / rb) ** 2 <= 1.0
        if not bool(m.any()):
            continue
        s = R[int(torch.randint(N, (), generator=g))].double()
        amp = 0.05 + 0.45 * float(torch.rand((), generator=g))
        k = torch.arange(1, 5, dtype=torch.float64)
        ph = torch.rand(4, generator=g, dtype=torch.float64) * 2 * math.pi
        w = torch.randn(4, generator=g, dtype=torch.float64)
        curve = (w[:, None] * torch.cos(2 * math.pi * k[:, None] * t[None] + ph[:, None])).sum(0)
        curve = amp * curve / curve.abs().max().clamp(min=1e-12)
        bright = 0.6 + float(torch.rand((), generator=g))
        s = s * torch.exp(curve) * bright
        M.append(m)
        S.append(((s - mean) / std).float().view(c, 1, 1) * 255.0)
        B.append(0.7 * float(torch.rand((), generator=g)))
    return torch.stack(M), torch.stack(S), torch.tensor(B)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--hsi-out", default="runs/hsi_train")
    ap.add_argument("--part", choices=["dev", "held", "all"], default="dev")
    ap.add_argument("--bank", type=int, default=2000, help="simulated anomalies per scene")
    ap.add_argument("--tag", default="", help="name of this configuration in the results")
    ap.add_argument("--ignore", type=float, default=0.10, help="share of the scene not taken as normal (largest RX)")
    own, rest = ap.parse_known_args()
    if "--crop" not in rest:
        rest += ["--crop", "48"]
    a = TG.finish_args(TG.build_parser(sets_required=False).parse_args(TG.expand_presets(["--sa", "--input-map", "rx"] + rest)))
    if a.threads:
        torch.set_num_threads(a.threads)
    TG.TP.ARCH.update(width=a.width, d=a.d)
    name = own.tag or TG.result_name(a)
    keys = {"dev": HSI_DEV, "held": HSI_HELD, "all": HSI_DEV + HSI_HELD}[own.part]
    out = Path(own.hsi_out)
    out.mkdir(parents=True, exist_ok=True)
    for f in scenes(Path(own.data), []):
        key = f"{f.parent.name}/{f.stem}"
        if key not in keys:
            continue
        d = sio.loadmat(f)
        raw = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)        # (c, H, W)
        mean, std = raw.mean((1, 2)), raw.std((1, 2)).clamp(min=1e-6)
        X = ((raw - mean[:, None, None]) / std[:, None, None]).float()[None]         # (1, c, H, W)
        y = torch.from_numpy(d["map"] > 0)
        c, H, W = X.shape[1:]
        bank = spectral_bank(raw.flatten(1).t(), mean, std, a.crop, own.bank, seed=17)
        ign = None
        if own.ignore > 0:                               # the likely real anomalies: not taken as normal
            u = TG.rx_image(X.double().flatten(2).transpose(1, 2), "robust", trim=0.9)[0]
            ign = (u > torch.quantile(u, 1.0 - own.ignore)).view(1, H, W)
        stats = (torch.zeros(c), torch.ones(c))
        path = out / f"{key.replace('/', '__')}.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        for seed in a.seeds:
            k = f"{name} s{seed}"
            if k in res:
                continue
            t0 = time.time()
            net, _ = TG.train(X, torch.zeros(1, H, W), 0.0, seed, a, a.device, None, bank, stats, ign)
            t_train = time.time() - t0
            with torch.no_grad():
                t1 = time.perf_counter()
                s = net(X.to(a.device)).flatten().double().cpu()
                t_inf = time.perf_counter() - t1
                torch.manual_seed(seed)
                u0 = TG.build(c, a, seed).eval()(X).flatten().double()
            r = {"AUROC": auroc(s, y.flatten()), "AUPRC": auprc(s, y.flatten()),
                 "untrained AUROC": auroc(u0, y.flatten()), "untrained AUPRC": auprc(u0, y.flatten()),
                 "train seconds": t_train, "inference seconds": t_inf, "parameters": net.n_parameters(),
                 "nonfinite steps": net.nonfinite_steps, "bands": c, "pixels": H * W}
            res[k] = r
            path.write_text(json.dumps(res, indent=1))
            print(f"{key} s{seed} {name}: AUROC {r['AUROC']:.4f} AUPRC {r['AUPRC']:.3f} (untrained {r['untrained AUROC']:.4f}"
                  f" / {r['untrained AUPRC']:.3f}; {t_train:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
