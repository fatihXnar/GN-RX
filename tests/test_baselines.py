"""Checks of the classical RX baselines: shapes, agreement between exact and approximate kernel RX."""
import torch

from cnrx.baselines import krx, nrx, rlr_rx, rrx
from cnrx.evaluate import raw_rx


def _image(seed=0, n=16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, n, n, generator=g)
    x[:, 5:8, 5:8] += 4.0                        # a bright patch
    return x


def _corr(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def test_shapes_and_finite():
    x = _image()
    for s in (krx(x, 1.0, (1e-3,))[1e-3], rrx(x), rrx(x, orthogonal=True), nrx(x, m=64), rlr_rx(x)):
        assert s.shape == x.shape[1:]
        assert torch.isfinite(s).all()


def test_nystrom_with_all_landmarks_equals_krx():
    x = _image(1)
    assert _corr(krx(x, 1.0, (1e-3,))[1e-3], nrx(x, 1.0, 1e-3, m=x[0].numel())) > 0.9999


def test_random_features_approach_krx():
    x = _image(2)
    exact = krx(x, 1.0, (1e-2,))[1e-2]
    assert _corr(exact, rrx(x, 1.0, 1e-2, D=4096)) > 0.99
    assert _corr(exact, rrx(x, 1.0, 1e-2, D=4096, orthogonal=True)) > 0.99


def test_patch_is_detected():
    x = _image(3)
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[5:8, 5:8] = True
    for s in (raw_rx(x[None])[0], krx(x, 2.0, (1e-2,))[1e-2], rrx(x, 2.0, 1e-2), nrx(x, 2.0, 1e-2, m=64)):
        assert s[mask].mean() > 2 * s[~mask].mean()
