"""--bg2 (30 Nov, screen 5): a two-component background in the last RX pass."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import toy   # noqa: E402


def _two_backgrounds(seed=0):
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(1, 6000, 4, generator=g, dtype=torch.float64)
    Z[0, :3000, 0] += 8.0                                # two background types, half of the image each
    Z[0, 5990:] = torch.tensor([4.0, 6.0, 6.0, 6.0], dtype=torch.float64)   # a small anomaly between them
    return Z


def test_two_components_fit_two_backgrounds():
    Z = _two_backgrounds()
    w = torch.ones(1, 6000, dtype=torch.float64)
    u1 = TG.maha(Z, *TG.wstats(Z, w))
    u2 = TG.two_component(Z, w)
    bg = slice(0, 5990)
    assert float(u2[0, bg].mean()) < 1.5                 # each background type sits near its own component
    an1 = float(u1[0, 5990:].mean()) / float(u1[0, bg].mean())
    an2 = float(u2[0, 5990:].mean()) / float(u2[0, bg].mean())
    assert an2 > an1                                     # the anomaly stands out more against two components


def test_bg2_gradient_and_rx_image():
    Z = _two_backgrounds().requires_grad_(True)
    fn = lambda u: torch.log1p(u) - 1.4
    u = TG.rx_image(Z, "em", fn, trim=0.9, em_steps=1, bg2=True)
    u.sum().backward()
    assert Z.grad is not None and torch.isfinite(Z.grad).all()
    try:
        TG.rx_image(Z.detach(), "plain", fn, bg2=True)
        raise AssertionError("plain RX with --bg2 must be refused")
    except ValueError:
        pass


def test_bg2_trains_packed_and_names_results():
    X, Y, K = toy(n=16)
    a = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(
        ["--steps", "4", "--fraction", "0.5", "--head-mode", "center", "--trim", "0.9", "--d", "4", "--bg2"])))
    nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], a, "cpu")
    assert all(n.bg2 for n in nets) and " bg2" in TG.result_name(a)
    with torch.no_grad():
        out = nets[0](X[:2])
    assert torch.isfinite(out).all()
