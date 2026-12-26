"""Classical nonlinear RX baselines on the input channels: KRX, RRX, ORX, NRX, and RLR-RX.

Every detector is global and in-sample. It fits the background to all N positions of one input and
scores the same positions, like RX on the input pixels (`evaluate.raw_rx`). All use the Gaussian kernel
k(x, y) = exp(-||x - y||^2 / (2 sigma^2)) with sigma = scale * (median pairwise distance of the input).

KRX, RRX, ORX, and NRX score with a ridge-regularized covariance in the (implicit or explicit)
feature space:
    d_i = z_i^T (C + lambda I)^{-1} z_i,   C = Z^T Z / N,   lambda = ridge * trace(C).
The ridge is needed for in-sample KRX. With the exact pseudo-inverse, every position gets the same
leverage and the score carries no information.

  KRX    exact kernel RX (Kwon and Nasrabadi, 2005), from the eigendecomposition of the centered
         N x N Gram matrix: d_i = sum_j U_ij^2 l_j / (l_j / N + lambda).
  RRX    random Fourier features (Nar et al., 2018; Padron-Hidalgo et al., 2021).
  ORX    orthogonal random features (Padron-Hidalgo et al., 2021): the Gaussian directions are replaced
         by orthogonal blocks with chi-distributed norms.
  NRX    Nystrom features from m random landmark positions (Padron-Hidalgo et al., 2021).
  RLR-RX random Fourier features with the adaptive low-rank rule of the LRRX layer and no encoder
         (Yapici and Nar, 2023, with the rank rule of this paper).
"""
from __future__ import annotations

import math

import torch

from .layer import LRRX
from .rff import estimate_bandwidth


def _positions(x: torch.Tensor) -> torch.Tensor:
    """(C, *S) -> (N, C) in float64."""
    return x.flatten(1).T.double()


def median_bandwidth(P: torch.Tensor, seed: int = 0) -> float:
    return estimate_bandwidth(P, num_pairs=20_000, generator=torch.Generator().manual_seed(seed))


def _ridge_rx(Phi: torch.Tensor, ridge: float) -> torch.Tensor:
    """Ridge RX in an explicit feature space. Phi: (N, D) -> (N,)."""
    Z = Phi - Phi.mean(dim=0, keepdim=True)
    C = Z.T @ Z / Z.shape[0]
    lam = ridge * C.diagonal().sum() + 1e-12
    A = C + lam * torch.eye(C.shape[0], dtype=C.dtype, device=C.device)
    return (Z * torch.linalg.solve(A, Z.T).T).sum(dim=1)


def krx(x: torch.Tensor, scale: float = 1.0, ridges=(1e-3,), seed: int = 0) -> dict[float, torch.Tensor]:
    """Exact in-sample kernel RX for one input x: (C, *S). Returns {ridge: scores (*S)}.

    One eigendecomposition serves all ridges. Cost O(N^3), memory O(N^2): small inputs only.
    """
    P = _positions(x)
    N = P.shape[0]
    sigma = scale * median_bandwidth(P, seed)
    K = torch.exp(-torch.cdist(P, P).pow(2) / (2 * sigma ** 2))
    K = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()     # H K H
    l, U = torch.linalg.eigh(K)
    l = l.clamp(min=0)
    total = l.sum() / N                                                        # trace(C)
    U2 = U.pow(2)
    out = {}
    for r in ridges:
        w = l / (l / N + r * total + 1e-12)
        out[r] = (U2 @ w).float().reshape(x.shape[1:])
    return out


def rrx(x: torch.Tensor, scale: float = 1.0, ridge: float = 1e-3, D: int = 256, seed: int = 0,
        orthogonal: bool = False) -> torch.Tensor:
    """RRX (orthogonal=False) or ORX (orthogonal=True) for one input x: (C, *S)."""
    P = _positions(x)
    d = P.shape[1]
    sigma = scale * median_bandwidth(P, seed)
    g = torch.Generator().manual_seed(seed)
    if orthogonal:
        blocks = []
        for _ in range(math.ceil(D / d)):
            Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
            norms = torch.randn(d, d, generator=g, dtype=torch.float64).norm(dim=1)   # chi(d) lengths
            blocks.append(norms[:, None] * Q)
        W = torch.cat(blocks)[:D] / sigma
    else:
        W = torch.randn(D, d, generator=g, dtype=torch.float64) / sigma
    b = torch.rand(D, generator=g, dtype=torch.float64) * (2 * math.pi)
    W, b = W.to(P.device), b.to(P.device)                     # random draws on the CPU, so results match
    Phi = math.sqrt(2.0 / D) * torch.cos(P @ W.T + b)
    return _ridge_rx(Phi, ridge).float().reshape(x.shape[1:])


def nrx(x: torch.Tensor, scale: float = 1.0, ridge: float = 1e-3, m: int = 256, seed: int = 0) -> torch.Tensor:
    """Nystrom RX for one input x: (C, *S), with m landmarks drawn from its own positions."""
    P = _positions(x)
    sigma = scale * median_bandwidth(P, seed)
    g = torch.Generator().manual_seed(seed)
    L = P[torch.randperm(P.shape[0], generator=g)[:m].to(P.device)]
    k = lambda A, B: torch.exp(-torch.cdist(A, B).pow(2) / (2 * sigma ** 2))
    lm, Um = torch.linalg.eigh(k(L, L))
    keep = lm > lm.max() * 1e-10
    Phi = k(P, L) @ (Um[:, keep] / lm[keep].sqrt())
    return _ridge_rx(Phi, ridge).float().reshape(x.shape[1:])


@torch.no_grad()
def rlr_rx(x: torch.Tensor, scale: float = 1.0, D: int = 64, rho: float = 0.9999, tau_rel: float = 1e-4,
           seed: int = 0) -> torch.Tensor:
    """RFF plus the adaptive low-rank rule of the LRRX layer, applied to the input channels."""
    P = _positions(x).float()
    layer = LRRX(P.shape[1], D, rho=rho, tau_rel=tau_rel).to(P.device)
    layer.rff.initialize(P, seed=seed, num_pairs=20_000, scale=scale)
    return layer(P[None]).u[0].reshape(x.shape[1:])
