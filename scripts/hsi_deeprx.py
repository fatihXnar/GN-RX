"""Deep-RX (Song, Shi and Chen, IGARSS 2023) on the hyperspectral scenes, as its paper specifies it: a variational
autoencoder on single pixel spectra, trained on the scene itself, and RX on its latent codes.

From the paper (Sections 3-4): fully connected encoder with hidden layers 128, 64, 32 and a latent dimension of 10;
a mirrored decoder; loss lambda1 / N sum ||x - x'||^2 + lambda2 KL(q(z | x) || N(0, I)) with lambda1 = 0.1 and
lambda2 = 0.9; 300 epochs; then RX (eq. 4: background mean and covariance of the scene) on the latent codes of every
pixel. The paper leaves open the activation, the optimizer, the learning rate, the batch size, the preprocessing and
whether RX reads the sampled code or its mean; here: ReLU, Adam with learning rate 1e-3, batches of 256 pixels,
bands standardized over the scene (as every other detector in scripts/hsi_kernel_rx.py), and the latent mean (the
deterministic code). RX: classical global RX with a negligible ridge (cnrx.evaluate.raw_rx, 1e-6 x mean variance).
Each scene is its own training set (transductive, no labels), several seeds.

The convolutional Deep-RX of scripts/train_zero_baselines.py is our adaptation of the same idea to RGB images (a
pixel-wise VAE on three channels has nothing to learn from); this script is the faithful version on the data the
paper was written for. Its reported AUC: San Diego I 0.991, San Diego II 0.985, "Hyper Urban" 0.979.

    python scripts/hsi_deeprx.py --data ../Data/Real --out runs/hsi_deeprx --seeds 0 1 2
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
import torch
import torch.nn as nn

from cnrx.evaluate import auprc, auroc, raw_rx

HIDDEN, LATENT, LAM_REC, LAM_KL, EPOCHS = (128, 64, 32), 10, 0.1, 0.9, 300


class PixelVAE(nn.Module):
    """Deep-RX's VAE: B -> 128 -> 64 -> 32 -> (mu, log var) of dimension 10 -> 32 -> 64 -> 128 -> B."""

    def __init__(self, bands: int, hidden=HIDDEN, latent=LATENT):
        super().__init__()
        enc, d = [], bands
        for h in hidden:
            enc += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.enc = nn.Sequential(*enc)
        self.mu, self.logvar = nn.Linear(d, latent), nn.Linear(d, latent)
        dec, d = [], latent
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.ReLU()]
            d = h
        dec.append(nn.Linear(d, bands))
        self.dec = nn.Sequential(*dec)

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.dec(z), mu, logvar


def loss_fn(x, xr, mu, logvar):
    rec = ((x - xr) ** 2).sum(1).mean()                                    # 1 / N sum ||x - x'||^2
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()      # KL(q(z | x) || N(0, I))
    return LAM_REC * rec + LAM_KL * kl


def deeprx_scene(X: torch.Tensor, seed: int, epochs: int = EPOCHS, batch: int = 256, lr: float = 1e-3):
    """X (B, H, W) standardized -> scores (H, W) and the final training loss."""
    torch.manual_seed(seed)
    B, H, W = X.shape
    P = X.flatten(1).t().float()                                           # (N, B) pixel spectra
    m = PixelVAE(B)
    opt = torch.optim.Adam(m.parameters(), lr)
    g = torch.Generator().manual_seed(seed)
    last = float("nan")
    for _ in range(epochs):
        for idx in torch.randperm(len(P), generator=g).split(batch):
            xr, mu, logvar = m(P[idx])
            loss = loss_fn(P[idx], xr, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            last = float(loss)
    with torch.no_grad():
        mu = m.mu(m.enc(P))                                                # latent means of every pixel
    return raw_rx(mu.t().reshape(1, LATENT, H, W).double())[0], last


def main():
    from cnrx.hsi import scenes
    import scipy.io as sio
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../Data/Real")
    ap.add_argument("--out", default="runs/hsi_deeprx")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--scenes", nargs="+", default=[], help="only these scenes (file stems)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    R = {}
    for f in scenes(Path(a.data), a.scenes):
        key = f"{f.parent.name}/{f.stem}"
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        per = []
        for s in a.seeds:
            t0 = time.perf_counter()
            sc, last = deeprx_scene(X, s, a.epochs)
            per.append({"seed": s, "AUROC": auroc(sc.flatten(), y), "AUPRC": auprc(sc.flatten(), y),
                        "seconds": time.perf_counter() - t0, "final loss": last})
        R[key] = {"bands": X.shape[0], "pixels": X.shape[1] * X.shape[2], "seeds": per,
                  **{k: float(np.mean([p[k] for p in per])) for k in ("AUROC", "AUPRC", "seconds")},
                  "AUROC sd": float(np.std([p["AUROC"] for p in per]))}
        print(f"{key}: AUROC {R[key]['AUROC']:.4f} (sd {R[key]['AUROC sd']:.4f}), AUPRC {R[key]['AUPRC']:.3f}, "
              f"{R[key]['seconds']:.0f} s per seed", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"epochs": a.epochs, "seeds": a.seeds, "scenes": R}, indent=1))
    L = ["# Deep-RX (pixel VAE as its paper) on the hyperspectral scenes", "",
         f"{a.epochs} epochs, seeds {a.seeds}; mean over seeds.", "", "| Scene | Bands | AUROC | sd | AUPRC | s per seed |",
         "|---|---|---|---|---|---|"]
    L += [f"| {k} | {r['bands']} | {r['AUROC']:.4f} | {r['AUROC sd']:.4f} | {r['AUPRC']:.3f} | {r['seconds']:.0f} |"
          for k, r in R.items()]
    if R:
        L.append(f"| **Mean ({len(R)})** | | **{np.mean([r['AUROC'] for r in R.values()]):.4f}** | | "
                 f"{np.mean([r['AUPRC'] for r in R.values()]):.3f} | |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
