"""Detectors with an ImageNet-pretrained backbone on the 15 hyperspectral scenes. These backbones take three channels, so each scene is reduced to its first three principal
components (over the pixels of the scene, standardized bands), each scaled to [0, 1] with its 1st and 99th percentile:
the usual way to put such data through an RGB network.

Transductive and without labels, as the untrained GN-RX and Deep-RX are run on these scenes: every detector is fitted
on --crops random crops of --crop pixels of the scene itself (its real anomalies included, unlabeled) and scores the
whole scene.
  PaDiM, PatchCore   train_zero_baselines.py (their settings; network input 224 x 224)
  EfficientAD-S      efficientad.py (its networks, 256 x 256), --effad-steps steps instead of 70,000 (15 scenes)
Results: <out>/<family>__<scene>.json, AUROC and AUPRC per method and seed; <out>/summary.md (means over the scenes).
  python scripts/hsi_pretrained.py --data ../Data/Real --out runs/hsi_pretrained --seeds 0 1 2
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

import efficientad as EA
import train_zero_baselines as Z
from gnrx.evaluate import auprc, auroc
from gnrx.hsi import crops, scenes


def pca3(cube: np.ndarray) -> torch.Tensor:
    """(H, W, c) -> (3, H, W) in [0, 1]: the first three principal components of the standardized bands."""
    H, W, c = cube.shape
    P = cube.reshape(-1, c).astype(np.float64)
    P = (P - P.mean(0)) / np.maximum(P.std(0), 1e-12)
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    Q = P @ Vt[:3].T
    lo, hi = np.percentile(Q, 1, axis=0), np.percentile(Q, 99, axis=0)
    Q = np.clip((Q - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
    return torch.from_numpy(Q.T.reshape(3, H, W)).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["padim", "patchcore", "effad"], choices=["padim", "patchcore", "effad"])
    ap.add_argument("--crops", type=int, default=64)
    ap.add_argument("--crop", type=int, default=48)
    ap.add_argument("--effad-steps", type=int, default=10000)
    ap.add_argument("--dtd", default="../Data/External/DTD")
    ap.add_argument("--weights-dir", default="../Data/External/efficientad")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true", help="random backbones, 20 EfficientAD steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z.NET_SIZE = 224
    for f in scenes(Path(a.data), a.only):
        d = sio.loadmat(f)
        x = pca3(d["data"])
        y = torch.from_numpy(d["map"] > 0).flatten()
        path = out / f"{f.parent.name}__{f.stem}.json"
        R = json.loads(path.read_text()) if path.exists() else {}
        for seed in a.seeds:
            Xtr = crops(x, a.crops, min(a.crop, *x.shape[1:]), torch.Generator().manual_seed(seed))
            todo = [m for m in a.methods if f"{m} s{seed}" not in R]
            for m in todo:
                t0 = time.time()
                if m == "padim":
                    s = Z.padim(Xtr, x[None], seed, a.device, not a.smoke, batch=16)["PaDiM"][0]
                elif m == "patchcore":
                    s = Z.patchcore(Xtr, x[None], seed, a.device, not a.smoke, batch=16)[0]
                else:
                    steps = 20 if a.smoke else a.effad_steps
                    model, _, _ = EA.train(Xtr, seed, a.device, steps, Path(a.dtd), Path(a.weights_dir), a.smoke,
                                           log_every=0)
                    hold = crops(x, 8, min(a.crop, *x.shape[1:]), torch.Generator().manual_seed(seed + 500))
                    model.calibrate(hold, a.device)
                    s = model.maps(x[None], a.device)
                s = s.flatten().double()
                R[f"{m} s{seed}"] = {"AUROC": auroc(s, y), "AUPRC": auprc(s, y), "seconds": time.time() - t0,
                                     "bands": int(d["data"].shape[2])}
                path.write_text(json.dumps(R, indent=1))
                print(f"{f.stem} {m} s{seed}: AUROC {R[f'{m} s{seed}']['AUROC']:.4f} AUPRC {R[f'{m} s{seed}']['AUPRC']:.3f}",
                      flush=True)
    rows = {}
    for p in sorted(out.glob("*__*.json")):
        for k, v in json.loads(p.read_text()).items():
            m = k.rsplit(" s", 1)[0]
            rows.setdefault(m, {}).setdefault(p.stem, []).append(v)
    L = ["# Pretrained detectors on the 15 hyperspectral scenes (first three principal components, transductive)", "",
         "| Method | Scenes | Mean AUROC | Mean AUPRC |", "|---|---|---|---|"]
    for m, S in rows.items():
        au = [st.mean(v["AUROC"] for v in r) for r in S.values()]
        ap_ = [st.mean(v["AUPRC"] for v in r) for r in S.values()]
        L.append(f"| {m} | {len(S)} | {st.mean(au):.4f} | {st.mean(ap_):.4f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
