"""Two-stage decomposition (Z^T Z eigendecomposition + CholeskyQR2) against the thin SVD."""
import torch

from gnrx.layer import LRRX
from gnrx.layer import LowRankRXFunction, two_stage_svd


def _features(seed=0, N=2048, d=6, D=48):
    g = torch.Generator().manual_seed(seed)
    F = torch.randn(1, N, d, generator=g)
    F[0, :40] += 3.0                                   # a few outlying positions
    layer = LRRX(d, D)
    layer.rff.initialize(F[0], seed=seed)
    Phi = layer.rff(F)
    return Phi - Phi.mean(dim=1, keepdim=True)


def test_two_stage_matches_svd_in_fp32():
    Z = _features()[0]
    U, S, Vh, k, ok = two_stage_svd(Z)
    assert ok
    S_ref = torch.linalg.svdvals(Z.double())
    top = S_ref[:k]
    assert float(((S[:k].double() - top).abs() / top).max()) < 1e-4
    # the retained left subspace spans the same space as the reference
    U_ref = torch.linalg.svd(Z.double(), full_matrices=False)[0][:, :10]
    overlap = torch.linalg.svdvals(U[:, :10].double().T @ U_ref)
    assert float(overlap.min()) > 1 - 1e-4


def test_scores_ranks_and_gradients_agree():
    Z = _features(1).requires_grad_(True)
    valid = torch.ones(1, dtype=torch.bool)
    out_svd = LowRankRXFunction.apply(Z, valid, 0.9999, 1e-4, 2.0 ** -12, None, "svd")
    out_two = LowRankRXFunction.apply(Z, valid, 0.9999, 1e-4, 2.0 ** -12, None, "two_stage")
    assert int(out_svd[1]) == int(out_two[1])
    u1, u2 = out_svd[0], out_two[0]
    assert float((u1 - u2).abs().max() / u1.mean()) < 1e-3
    w = torch.randn_like(u1)
    g1, = torch.autograd.grad((w * u1).sum(), Z)
    g2, = torch.autograd.grad((w * u2).sum(), Z)
    assert float((g1 - g2).norm() / g1.norm()) < 1e-3


def test_rejects_too_small_tau():
    import pytest
    with pytest.raises(ValueError):
        LRRX(4, 16, tau_rel=1e-8, decomposition="two_stage")
