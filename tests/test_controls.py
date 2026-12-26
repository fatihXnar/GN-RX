"""Controls: shapes, parameter counts, and local RX on a bright patch."""
import torch

from gnrx.networks import NetConfig
from gnrx.controls import CompactUNet, PointwiseModel, local_rx


def test_shapes():
    x = torch.randn(2, 3, 32, 32)
    assert PointwiseModel(NetConfig())(x).shape == (2, 32, 32)
    assert CompactUNet(3, 8)(x).shape == (2, 32, 32)


def test_local_rx_finds_a_patch_and_matches_a_direct_window():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, 24, 24, generator=g)
    x[:, :, 10:13, 10:13] += 5.0
    s = local_rx(x, 9, 5, 1e-6)
    mask = torch.zeros(24, 24, dtype=torch.bool)
    mask[10:13, 10:13] = True
    assert s[0][mask].mean() > 5 * s[0][~mask].mean()
    # direct computation at one interior position
    i, j = 6, 15
    win = torch.ones(24, 24, dtype=torch.bool)
    win[:] = False
    win[i - 4:i + 5, j - 4:j + 5] = True
    win[i - 2:i + 3, j - 2:j + 3] = False
    b = x[0][:, win].T.double()
    mu, C = b.mean(0), torch.cov(b.T, correction=0)
    C = C + 1e-6 * C.trace() * torch.eye(3, dtype=C.dtype)
    z = x[0][:, i, j].double() - mu
    assert abs(float(z @ torch.linalg.solve(C, z)) - float(s[0, i, j])) < 1e-3
