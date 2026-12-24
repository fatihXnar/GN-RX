"""Exact, synchronization-free linear algebra of CN-RX (Nov. 2026 speed-up).

The original code inverted the covariances with chol_inverse (below; the legacy path), which asks the GPU whether the Cholesky
factorization failed (bool(info.any())): the CPU then waits for the GPU two to three times per training step or
inference call, and torch.compile has to split the graph there. The functions below give the same values without
waiting: a failed factorization is replaced on the device (torch.where) by one with a larger ridge, as in
cnrx/cnrx_fast.py. Failures do not occur with the ridges of CN-RX; they are counted on the device (fails) and can be
checked once at the end of a run.

schur_map gives the feature term of CN-RX in its direct form. For the joint vector z = [x, f] and the regularized
reference covariance C (blocks C_xx, C_xf, C_ff), the conditional distance
    u(f | x) = u_ref(z) - u_ref(x) = |W r|^2,   r = (f - mu_f) - A (x - mu_x),   A = C_fx C_xx^-1,
with S = C_ff - A C_xf = L L^T and W = L^-1 (Schur complement). So u(f | x) = |G z + g|^2 with one fixed linear map
G = [-W A, W] (d_f x (c + d_f)) and g = -G mu. This is the same number as the difference of the two distances,
without subtracting two large distances (better rounding), and it needs one d_f x D map per pixel instead of two
D x D and c x c quadratic forms. The map is computed in float64 (the matrices are tiny) and returned in the dtype of C.
"""
from __future__ import annotations

import torch


def small_inverse(C: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of (..., n, n) for n = 1, 2, 3 (adjugate over determinant)."""
    n = C.shape[-1]
    if n == 1:
        return 1.0 / C
    if n == 2:
        a, b, c, d = C[..., 0, 0], C[..., 0, 1], C[..., 1, 0], C[..., 1, 1]
        det = a * d - b * c
        return torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2) / det[..., None, None]
    a, b, c = C[..., 0, 0], C[..., 0, 1], C[..., 0, 2]
    d, e, f = C[..., 1, 0], C[..., 1, 1], C[..., 1, 2]
    g, h, i = C[..., 2, 0], C[..., 2, 1], C[..., 2, 2]
    A, B, Cc = e * i - f * h, -(d * i - f * g), d * h - e * g
    D, E, Fc = -(b * i - c * h), a * i - c * g, -(a * h - b * g)
    G, H, I = b * f - c * e, -(a * f - c * d), a * e - b * d
    det = a * A + b * B + c * Cc
    adj = torch.stack([torch.stack([A, D, G], -1), torch.stack([B, E, H], -1), torch.stack([Cc, Fc, I], -1)], -2)
    return adj / det[..., None, None]


RIDGES = (1e-2,)                    # the ridge tried after a failed factorization (times the mean variance)


def chol_nosync(C: torch.Tensor, fails: torch.Tensor | None = None) -> torch.Tensor:
    """Cholesky factor L of SPD matrices (..., n, n) without a host sync. Where the factorization fails, the matrix
    gets a ridge of 1e-2 times its mean variance (the first step of fastmath.chol_inverse, which then tries 1e-1
    to 10). A matrix that still fails is counted 1000 times in fails."""
    L, info = torch.linalg.cholesky_ex(C)
    bad = info != 0
    if fails is not None:
        fails += bad.sum()
    eye = torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
    scale = C.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp(min=1e-12)
    for r in RIDGES:                  # computed always (tiny matrices); used only where the factorization failed
        L2, info2 = torch.linalg.cholesky_ex(C + r * scale * eye)
        L = torch.where(bad[..., None, None], L2, L)
        bad = bad & (info2 != 0)
    if fails is not None:
        fails += bad.sum() * 1000     # still failing after the largest ridge: marked by thousands
    return L


def spd_inverse(C: torch.Tensor, fails: torch.Tensor | None = None) -> torch.Tensor:
    """Inverse of SPD matrices (..., n, n) without a host sync: closed form for n <= 3, Cholesky otherwise."""
    if C.shape[-1] <= 3:
        return small_inverse(C)
    return torch.cholesky_inverse(chol_nosync(C, fails))


def schur_map(Cr: torch.Tensor, mu: torch.Tensor, c: int, fails: torch.Tensor | None = None):
    """(G, g) with u(f | x) = |G z + g|^2 for z = [x, f] (see the module docstring). Cr (..., D, D) is the
    regularized reference covariance, mu (..., D) the reference mean, c the number of input channels.
    Returns G (..., d_f, D) and g (..., d_f) in the dtype of Cr; no gradient flows through them."""
    with torch.no_grad():
        C64, m64 = Cr.double(), mu.double()
        Cxx, Cxf, Cff = C64[..., :c, :c], C64[..., :c, c:], C64[..., c:, c:]
        A = (spd_inverse(Cxx, fails) @ Cxf).transpose(-1, -2)                    # (..., d_f, c): C_fx C_xx^-1
        S = Cff - A @ Cxf
        S = 0.5 * (S + S.transpose(-1, -2))
        L = chol_nosync(S, fails)
        eye = torch.eye(S.shape[-1], device=S.device, dtype=S.dtype).expand_as(S)
        W = torch.linalg.solve_triangular(L, eye, upper=False)                    # W = L^-1, |W r|^2 = r^T S^-1 r
        G = torch.cat([-W @ A, W], -1)
        g = -(G @ m64[..., None])[..., 0]
        return G.to(Cr.dtype), g.to(Cr.dtype)


def chol_inverse(C: torch.Tensor) -> torch.Tensor:
    """Inverse of a symmetric positive definite matrix (or a batch) via Cholesky, with a host sync. If the
    factorization fails, the ridge is raised 10x (at most 4 times), so a rare ill-conditioned batch cannot stop a run
    (the legacy path, train_cnrx.LEGACY; the default path uses spd_inverse)."""
    eye = torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
    scale = C.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp(min=1e-12)
    for k in range(5):
        L, info = torch.linalg.cholesky_ex(C + (0.0 if k == 0 else 10.0 ** (k - 3)) * scale * eye)
        if not bool((info != 0).any()):
            return torch.cholesky_inverse(L)
    raise RuntimeError("covariance is not positive definite")
