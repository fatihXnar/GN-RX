"""Unit tests for the LRRX layer. Each test names the paper result it checks.

Run with:  pytest -q
"""
import math

import pytest
import torch

from cnrx.layer import (LRRX, FP32_EPS, LowRankRXFunction, Status, flatten_positions,
                        frozen_basis_scores, select_rank, unflatten_positions)
from cnrx.rff import estimate_bandwidth



@pytest.fixture(autouse=True)
def _float64():
    """These tests run in float64. The setting is restored after each test."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def centered_with_singular_values(sig, N, seed=0):
    """Z = U diag(sig) V^T with columns of U orthogonal to 1 (so Z is centered)."""
    g = torch.Generator().manual_seed(seed)
    D = len(sig)
    M = torch.randn(N, D + 1, generator=g)
    M[:, 0] = 1.0
    Qm, _ = torch.linalg.qr(M)
    U = Qm[:, 1:]                       # orthonormal and orthogonal to 1
    V, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    return U @ torch.diag(torch.tensor(sig)) @ V.T


def random_Z(B=3, N=120, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    Phi = torch.randn(B, N, D, generator=g) @ torch.randn(D, D, generator=g)
    return Phi - Phi.mean(dim=1, keepdim=True)


def run(Z, rho=0.9999, tau=1e-4, eps=FP32_EPS):
    valid = torch.ones(Z.shape[0], dtype=torch.bool)
    return LowRankRXFunction.apply(Z, valid, rho, tau, eps, None)


# ---------------------------------------------------------------- forward pass

def test_leverage_identity_and_bounds():
    """Proposition 2: s_i = N ||U_r(i,:)||^2, sum s = N r, 0 <= s_i <= N - 1. Also u = s / r has unit mean."""
    Z = random_Z()
    u, rank, status, _, _ = run(Z)
    assert (status == Status.VALID).all()
    N = Z.shape[1]
    for h in range(Z.shape[0]):
        r = int(rank[h])
        s = u[h] * r
        assert torch.isclose(s.sum(), torch.tensor(float(N * r)))
        assert s.min() >= 0 and s.max() <= N - 1 + 1e-9
        assert torch.isclose(u[h].mean(), torch.tensor(1.0))


def test_scores_equal_truncated_pseudoinverse():
    """Eq. 5 with the SVD basis equals the leverage form of Eq. 8."""
    Z = random_Z(B=1)[0]
    u, rank, *_ = run(Z[None])
    r = int(rank[0])
    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    s_ref = frozen_basis_scores(Z, Vh[:r].T)
    assert torch.allclose(u[0] * r, s_ref, rtol=1e-9, atol=1e-9)


def test_rank_rule_worked_example():
    """Eq. 4 on the slide example: lambda = (5, 2, 0.5, 0.002, 1e-9) gives r_E = 4, r_N = 3, r = 3."""
    N = 400
    lam = torch.tensor([5.0, 2.0, 0.5, 0.002, 1e-9])
    sigma = (lam * N).sqrt()
    r, energy, cond = select_rank(sigma, N, rho=0.9999, tau_rel=1e-3, eps=FP32_EPS)
    assert r == 3
    assert energy == pytest.approx(7.5 / 7.502, rel=1e-9)   # energy miss: below rho
    assert cond == pytest.approx(5.0 / 0.5)


def test_condition_bound():
    """lambda_1 / lambda_r <= 1 / tau_rel for the selected rank."""
    for seed in range(5):
        Z = random_Z(B=1, seed=seed)[0]
        S = torch.linalg.svdvals(Z)
        for tau in (1e-2, 1e-3, 1e-4):
            r, _, cond = select_rank(S, Z.shape[0], rho=1.0, tau_rel=tau, eps=FP32_EPS)
            assert cond <= 1 / tau * (1 + 1e-12)


def test_gap_check_reduces_rank():
    """Nearly equal sigma_r and sigma_{r+1} make V_r ill-defined, so r is reduced (Appendix E)."""
    sig = [10.0, 5.0, 3.0, 3.0 * (1 - 1e-6), 1e-3]
    # rho = 0.9 puts the energy cut between sigma_3 and sigma_4, which are nearly equal.
    r, *_ = select_rank(torch.tensor(sig), 200, rho=0.9, tau_rel=1e-6, eps=FP32_EPS)
    assert r == 2
    # A near-equal pair inside the retained set is harmless: no reduction.
    r, *_ = select_rank(torch.tensor(sig), 200, rho=1.0, tau_rel=1e-6, eps=FP32_EPS)
    assert r == 4


def test_degenerate_sample():
    """eta_v <= eps: u = 1 and no gradient (Algorithm 1, step 2)."""
    layer = LRRX(in_dim=3, num_features=32)
    layer.rff.initialize(torch.randn(500, 3), seed=1)
    F = torch.zeros(2, 50, 3, requires_grad=True)          # constant features
    out = layer(F)
    assert (out.status == Status.DEGENERATE).all()
    assert torch.allclose(out.u, torch.ones_like(out.u))
    out.u.sum().backward()
    assert torch.count_nonzero(F.grad) == 0


def test_failure_returns_nan():
    """A numerical failure never returns a normal score."""
    Z = random_Z(B=2)
    Z[1, 0, 0] = float("nan")
    valid = torch.ones(2, dtype=torch.bool)
    u, rank, status, *_ = LowRankRXFunction.apply(Z, valid, 0.9999, 1e-4, FP32_EPS, None)
    assert int(status[1]) == Status.FAILURE and torch.isnan(u[1]).all()
    assert int(status[0]) == Status.VALID and torch.isfinite(u[0]).all()


def test_batch_independence():
    """Each sample is scored with its own statistics only."""
    Z = random_Z(B=3)
    u_all, *_ = run(Z)
    u_one, *_ = run(Z[1:2])
    assert torch.allclose(u_all[1], u_one[0])


# ---------------------------------------------------------------- backward pass

def test_backward_matches_frozen_reference_autograd():
    """Proposition 1: the closed form (Eq. 7) equals autograd through Eq. 5 with V_r frozen (Eq. 6)."""
    Z = random_Z(B=2, seed=3)
    w = torch.randn(Z.shape[:2], generator=torch.Generator().manual_seed(9))
    Zc = Z.clone().requires_grad_(True)
    u, rank, *_ = run(Zc)
    (w * u).sum().backward()
    for h in range(Z.shape[0]):
        r = int(rank[h])
        _, _, Vh = torch.linalg.svd(Z[h], full_matrices=False)
        Zr = Z[h].clone().requires_grad_(True)
        ((w[h] * frozen_basis_scores(Zr, Vh[:r].T.detach())) / r).sum().backward()
        rel = (Zc.grad[h] - Zr.grad).norm() / Zr.grad.norm()
        assert rel < 1e-9, rel


def test_backward_matches_finite_differences():
    """Eq. 7 against central finite differences of the frozen-basis model."""
    Z = random_Z(B=1, N=40, D=6, seed=4)[0]
    w = torch.randn(40, generator=torch.Generator().manual_seed(2))
    Zc = Z.clone()[None].requires_grad_(True)
    u, rank, *_ = run(Zc)
    (w * u[0]).sum().backward()
    r = int(rank[0])
    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    Vr = Vh[:r].T
    f = lambda X: (w * frozen_basis_scores(X, Vr)).sum() / r
    fd = torch.zeros_like(Z)
    h = 1e-6
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            E = torch.zeros_like(Z)
            E[i, j] = h
            fd[i, j] = (f(Z + E) - f(Z - E)) / (2 * h)
    assert (Zc.grad[0] - fd).norm() / fd.norm() < 1e-7


def test_gradient_orthogonal_to_retained_subspace():
    """Proposition 1: U_r^T dL/dZ = 0."""
    Z = random_Z(B=1, seed=5)
    Zc = Z.clone().requires_grad_(True)
    u, rank, *_ = run(Zc)
    (torch.randn_like(u) * u).sum().backward()
    U, _, _ = torch.linalg.svd(Z[0], full_matrices=False)
    Ur = U[:, : int(rank[0])]
    assert (Ur.T @ Zc.grad[0]).norm() / Zc.grad[0].norm() < 1e-10


def test_gradient_through_rff_and_centering():
    """Eq. 16: autograd through the RFF map and centering matches finite differences in the features."""
    torch.manual_seed(0)
    layer = LRRX(in_dim=3, num_features=12, rho=0.9999, tau_rel=1e-4)
    layer.rff.initialize(torch.randn(300, 3), seed=7)
    F = torch.randn(1, 30, 3)
    w = torch.randn(1, 30)
    Fc = F.clone().requires_grad_(True)
    out = layer(Fc)
    (w * out.u).sum().backward()
    r = int(out.rank[0])
    Phi = layer.rff(F)[0]
    Z = Phi - Phi.mean(0)
    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    Vr = Vh[:r].T

    def f(Fv):
        P = layer.rff(Fv[None])[0]
        return (w[0] * frozen_basis_scores(P - P.mean(0), Vr)).sum() / r

    fd = torch.zeros_like(F[0])
    for i in range(F.shape[1]):
        for j in range(F.shape[2]):
            E = torch.zeros_like(F[0])
            E[i, j] = 1e-6
            fd[i, j] = (f(F[0] + E) - f(F[0] - E)) / 2e-6
    assert (Fc.grad[0] - fd).norm() / fd.norm() < 1e-6


def test_covariance_term_matters():
    """Dropping the second term of Eq. 6 gives a clearly wrong gradient."""
    Z = random_Z(B=1, seed=6)[0]
    N = Z.shape[0]
    g = torch.randn(N, generator=torch.Generator().manual_seed(1))
    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    Vr = Vh[:5].T
    Zr = Z.clone().requires_grad_(True)
    (g * frozen_basis_scores(Zr, Vr)).sum().backward()
    Q = Z @ Vr
    M = torch.linalg.inv(Q.T @ Q / N)
    naive = 2 * (g[:, None] * Q) @ M @ Vr.T
    assert (naive - Zr.grad).norm() / Zr.grad.norm() > 1e-2


# ---------------------------------------------------------------- RFF map and helpers

def test_rff_kernel_and_row_norms():
    """Eq. 2 approximates exp(-||x-y||^2/(2 sigma^2)), and rows have squared norm close to one."""
    rff_dim = 20000
    from cnrx.rff import RFFMap
    m = RFFMap(4, rff_dim)
    x = torch.randn(400, 4)
    m.initialize(x, seed=3)
    phi = m(x[:50])
    k = torch.exp(-torch.cdist(x[:50], x[:50]) ** 2 / (2 * float(m.sigma) ** 2))
    assert (phi @ phi.T - k).abs().max() < 0.05
    assert (phi.pow(2).sum(1) - 1).abs().max() < 0.05
    assert not any(p.requires_grad for p in m.parameters())


def test_bandwidth_is_median_positive_distance():
    """Eq. 25, and a clear error for collapsed features."""
    x = torch.randn(300, 2)
    sigma = estimate_bandwidth(x, num_pairs=200_000, generator=torch.Generator().manual_seed(0))
    exact = torch.pdist(x).median()
    assert sigma == pytest.approx(float(exact), rel=0.02)
    with pytest.raises(ValueError):
        estimate_bandwidth(torch.ones(10, 2))


def test_eta_v_range():
    """0 <= eta_v <= 1, and eta_v is differentiable (it feeds L_var)."""
    layer = LRRX(in_dim=3, num_features=64)
    layer.rff.initialize(torch.randn(500, 3), seed=2)
    F = torch.randn(4, 80, 3, requires_grad=True)
    out = layer(F)
    assert ((out.eta_v >= 0) & (out.eta_v <= 1)).all()
    out.eta_v.sum().backward()
    assert F.grad is not None and torch.isfinite(F.grad).all()


@pytest.mark.parametrize("grid", [(64,), (12, 10), (5, 6, 4)])
def test_flatten_positions_any_dimension(grid):
    """Eq. 1 for signals, images, and volumes."""
    x = torch.randn(2, 7, *grid)
    f = flatten_positions(x)
    assert f.shape == (2, math.prod(grid), 7)
    assert torch.equal(unflatten_positions(f[..., 0], grid), x[:, 0])


def test_fp32_close_to_fp64():
    """FP32 thin SVD gives scores close to FP64 (Appendix E accuracy argument)."""
    Z = random_Z(B=2, N=200, D=32, seed=8)
    u64, r64, *_ = run(Z, tau=1e-3)
    u32, r32, *_ = run(Z.float(), tau=1e-3)
    assert torch.equal(r64, r32)
    assert (u32.double() - u64).abs().max() / u64.abs().max() < 1e-4


def test_beta_null_law():
    """Gaussian rows, full rank: s_i / (N - 1) ~ Beta(r/2, (N - r - 1)/2) (zero-label threshold)."""
    stats = pytest.importorskip("scipy.stats")
    p, N, reps = 5, 200, 3000
    g = torch.Generator().manual_seed(11)
    vals = []
    for _ in range(reps):
        X = torch.randn(N, p, generator=g)
        Z = X - X.mean(0)
        U, _, _ = torch.linalg.svd(Z, full_matrices=False)
        vals.append(float(N * (U[0] ** 2).sum() / (N - 1)))
    assert stats.kstest(vals, stats.beta(p / 2, (N - p - 1) / 2).cdf).pvalue > 0.01
