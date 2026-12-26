"""CFAR thresholding (gnrx/cfar.py, scripts/cfar_eval.py): the empirical and analytic thresholds hold their
false-alarm share, the region and mask measures, and the hyperspectral RX scores of cfar_eval."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnrx import cfar  # noqa: E402


def test_empirical_threshold_share():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(200_000, generator=g)
    for a in (1e-2, 1e-3, 1e-4):
        t = cfar.empirical_threshold(v, a)
        share = float((v > t).double().mean())
        assert share <= a + 1e-12
        assert share >= a - 2.0 / len(v)


def test_empirical_threshold_edge_cases():
    v = torch.tensor([1.0, 2.0, 3.0])
    assert cfar.empirical_threshold(v, 0.0) == 3.0                     # nothing above the maximum
    assert cfar.empirical_threshold(v, 1.0) < 1.0                      # everything above
    with pytest.raises(ValueError):
        cfar.empirical_threshold(torch.tensor([]), 0.1)


def test_chi2_threshold_gaussian():
    g = torch.Generator().manual_seed(1)
    D = 6
    z = torch.randn(400_000, D, generator=g, dtype=torch.float64)
    u = (z * z).sum(1) / D
    for a in (1e-2, 1e-3):
        far = float((u > cfar.chi2_threshold(a, D, D)).double().mean())
        assert abs(far - a) < 0.15 * a


def test_regions_and_area_threshold():
    m = np.zeros((10, 10), bool)
    m[0, 0] = True
    m[5:7, 5:8] = True                       # 6 pixels
    m[9, 9] = m[8, 8] = True                 # diagonal neighbours: one region of 2 (8-connectivity)
    assert cfar.largest_region(m) == 6
    assert cfar.largest_region(np.zeros((3, 3), bool)) == 0
    areas = np.array([0, 0, 1, 2, 3, 50])
    A = cfar.area_threshold(areas, 1 / 6)    # at most one image of six above A
    assert (areas > A).sum() <= 1 and A == 3


def test_mask_measures():
    Y = torch.zeros(2, 4, 4, dtype=torch.bool)
    Y[0, :2, :2] = True                                                  # 4 defect pixels in image 0
    s = torch.zeros(2, 4, 4)
    s[0, :2, :2] = 1.0; s[0, 0, 0] = -1.0                                # 3 of 4 found
    s[1, 3, 3] = 1.0                                                     # one false alarm on the clean image
    r = cfar.mask_measures(s, Y, 0.5)
    assert r["recall"] == pytest.approx(3 / 4)
    assert r["precision"] == pytest.approx(3 / 4)
    assert r["pixel FAR"] == pytest.approx(1 / 28)
    assert r["pixel FAR, defect-free images"] == pytest.approx(1 / 16)
    assert r["IoU"] == pytest.approx(3 / 5)
    assert r["F1"] == pytest.approx(0.75)
    V = torch.ones_like(Y); V[1, 3, 3] = False                           # the false alarm in the padding
    assert cfar.mask_measures(s, Y, 0.5, V)["pixel FAR"] == 0.0


def test_cfar_report_and_images():
    g = torch.Generator().manual_seed(2)
    cal = torch.randn(20, 16, 16, generator=g)
    test = torch.randn(10, 16, 16, generator=g)
    Y = torch.zeros(10, 16, 16, dtype=torch.bool)
    Y[:5, 4:8, 4:8] = True
    test[:5, 4:8, 4:8] += 6.0
    rep = cfar.cfar_report(cal, test, Y, [1e-2], 0.05)["0.01"]
    assert rep["recall"] > 0.9 and rep["image detection"] == 1.0
    assert rep["pixel FAR"] < 0.05


def test_hsi_scores_match_rx():
    import cfar_eval as CE
    import train_gnrx as TG
    g = torch.Generator().manual_seed(3)
    X = torch.randn(5, 30, 30, generator=g, dtype=torch.float64)
    u, dof, D = CE.hsi_u(X, "RX")
    assert (dof, D) == (5, 5)
    assert torch.allclose(u, TG.rx_image(X.flatten(1).t()[None], "plain").flatten())
    u2, dof2, D2 = CE.hsi_u(X, "GN-RX untrained")
    assert (dof2, D2) == (5, 17) and torch.isfinite(u2).all() and (u2 > -1e-9).all()
    # the robust background is fitted to 90% of the pixels: background u of a Gaussian scene near dof / D
    assert 0.5 * dof2 / D2 < float(u2.median()) < 1.5 * dof2 / D2


def test_hsi_untrained_u_is_robust_rx():
    """The inverted logit of the untrained GN-RX is exactly the robust-background RX of [x; 0] (D = c + 12)."""
    import math
    import cfar_eval as CE
    import train_gnrx as TG
    g = torch.Generator().manual_seed(4)
    X = torch.randn(4, 20, 20, generator=g, dtype=torch.float64)
    X[:, 2:4, 2:4] += 5.0
    u, _, D = CE.hsi_u(X, "GN-RX untrained")
    Z = torch.cat([X.flatten(1).t(), torch.zeros(400, D - 4, dtype=torch.float64)], 1)[None]
    v = TG.rx_image(Z, "em", logit_fn=lambda w: torch.log1p(w) - math.log(4), trim=0.9).flatten()
    assert torch.allclose(u, v, atol=1e-8)
    u2, dof2, D2 = CE.hsi_u(X, "GN-RX untrained, m = 2c")
    assert (dof2, D2) == (8, 20) and torch.isfinite(u2).all()
