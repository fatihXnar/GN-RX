"""Deep-RX as its paper specifies it (scripts/hsi_deeprx.py): the pixel VAE's layer sizes and loss, and a scene in
which a few foreign spectra are found."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import hsi_deeprx as DR  # noqa: E402
from cnrx.evaluate import auroc  # noqa: E402


def test_architecture_and_loss():
    m = DR.PixelVAE(50)
    sizes = [l.out_features for l in m.enc if isinstance(l, torch.nn.Linear)]
    assert sizes == [128, 64, 32] and m.mu.out_features == 10 and m.logvar.out_features == 10
    assert [l.out_features for l in m.dec if isinstance(l, torch.nn.Linear)] == [32, 64, 128, 50]
    x = torch.randn(7, 50)
    mu, logvar = torch.zeros(7, 10), torch.zeros(7, 10)
    assert abs(float(DR.loss_fn(x, x, mu, logvar))) < 1e-12               # perfect reconstruction, prior latent
    assert abs(float(DR.loss_fn(x, torch.zeros_like(x), mu, logvar)) - 0.1 * float((x ** 2).sum(1).mean())) < 1e-6


def test_scene_scores():
    g = torch.Generator().manual_seed(0)
    B, H, W = 20, 24, 24
    base = torch.randn(B, generator=g)
    X = base[:, None, None] + 0.1 * torch.randn(B, H, W, generator=g, dtype=torch.float32)
    y = torch.zeros(H, W, dtype=torch.bool); y[5:7, 5:7] = True
    X[:, y] += 2.0 * torch.randn(B, generator=g)[:, None]                   # a foreign spectrum
    X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True)
    s, last = DR.deeprx_scene(X.double(), 0, epochs=20, batch=64)
    assert s.shape == (H, W) and bool(torch.isfinite(s).all()) and last == last
    assert auroc(s.flatten(), y.flatten()) > 0.9
