"""--trim-fence (30 Nov): the trimmed share per image from its own distances, the same in every RX path."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG       # noqa: E402
import trim_sweep_hsi as TS   # noqa: E402


def test_fence_share_bounds_and_agrees_with_the_analysis():
    g = torch.Generator().manual_seed(0)
    u = torch.rand(3, 5000, generator=g, dtype=torch.float64) + 0.5
    u[1, :250] = 50.0                                    # 5% outliers in image 1
    keep = TG.fence_keep(u, 1.5)
    share = 1 - keep.double().mean(1)
    assert 0.005 - 1e-3 <= float(share[0]) <= 0.02          # no outliers: about the lower bound
    assert abs(float(share[1]) - 0.05) < 0.01                # the outliers and nothing more
    assert abs(float(share[1]) - TS.fence_share(u[1], 1.5)) < 2e-3
    v = torch.ones_like(u, dtype=torch.bool); v[:, ::2] = False
    kv = TG.fence_keep(u, 1.5, v)
    assert not bool(kv[~v].any())


def test_fence_same_in_every_path():
    torch.manual_seed(0)
    X = torch.randn(2, 3, 32, 40, dtype=torch.float64)
    X[1, :, 5:12, 5:12] += 4.0
    net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center").double().eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    old = TG.TRIM_FENCE[0], TG.FAST[0]
    try:
        TG.TRIM_FENCE[0] = 1.5
        outs = {}
        for fast in (False, True, "fused"):
            TG.FAST[0] = fast
            with torch.no_grad():
                outs[str(fast)] = net(X)
        ref = outs["False"]
        assert all(torch.allclose(o, ref, atol=1e-8) for o in outs.values())
        TG.TRIM_FENCE[0] = 0.0
        TG.FAST[0] = old[1]
        with torch.no_grad():
            assert not torch.allclose(net(X), ref)       # the fence changes the scores
    finally:
        TG.TRIM_FENCE[0], TG.FAST[0] = old
