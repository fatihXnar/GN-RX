"""The LRRX layer: adaptive low-rank in-sample RX scoring with the subspace-frozen backward pass.

Paper references:
  forward  = Algorithm 1, steps 2-6 (Eqs. 3-5, 8) and Appendix E
  backward = Algorithm 1, steps 7-8 (Proposition 1, Eq. 7)
The centering and the RFF map are ordinary differentiable operations, so autograd
applies Eq. 16 automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import nn

from .rff import RFFMap

#: Default tolerance epsilon = sqrt(unit roundoff of FP32) = 2^-12, about 2.4e-4 (Appendix E).
FP32_EPS = 2.0 ** -12


class Status(IntEnum):
    VALID = 0
    DEGENERATE = 1  # eta_v <= eps. Returns s = 0 and u = 1 (no location information).
    FAILURE = 2     # numerical failure. Returns NaN scores. Never a normal score.


def select_rank(sigma: torch.Tensor, n_positions: int, rho: float, tau_rel: float, eps: float):
    """Rank rule of Eq. 4 followed by the gap check (Appendix E).

    sigma: descending singular values of Z (1D tensor).
    Returns (r, achieved_energy, condition_number). r = 0 means failure.
    """
    lam = sigma.double() ** 2 / n_positions
    d_max = min(n_positions - 1, lam.numel())
    lam_d = lam[:d_max]
    total = lam_d.sum()
    if d_max < 1 or not torch.isfinite(total) or lam_d[0] <= 0:
        return 0, float("nan"), float("nan")
    cumulative = torch.cumsum(lam_d, 0)
    r_energy = int(torch.searchsorted(cumulative, rho * total)) + 1
    r_energy = min(r_energy, d_max)
    r_numerical = int((lam_d >= tau_rel * lam_d[0]).sum())
    r = min(r_energy, r_numerical)
    s = sigma.double()
    while r >= 1:
        next_sigma = s[r] if r < s.numel() else s.new_zeros(())
        if s[r - 1] - next_sigma > eps * s[0]:
            break
        r -= 1
    if r == 0:
        return 0, float("nan"), float("nan")
    energy = float(cumulative[r - 1] / total)
    cond = float(lam_d[0] / lam_d[r - 1])
    return r, energy, cond


def _thin_svd(work: torch.Tensor):
    """Batched thin SVD. If LAPACK fails, retry sample by sample and flag the failures."""
    try:
        U, S, Vh = torch.linalg.svd(work, full_matrices=False)
        return U, S, Vh, torch.ones(work.shape[0], dtype=torch.bool, device=work.device)
    except torch.linalg.LinAlgError:
        B, N, D = work.shape
        k = min(N, D)
        U = work.new_zeros(B, N, k)
        S = work.new_zeros(B, k)
        Vh = work.new_zeros(B, k, D)
        ok = torch.zeros(B, dtype=torch.bool, device=work.device)
        for h in range(B):
            try:
                U[h], S[h], Vh[h] = torch.linalg.svd(work[h], full_matrices=False)
                ok[h] = True
            except torch.linalg.LinAlgError:
                pass
        return U, S, Vh, ok


#: Stage 2 of the two-stage decomposition keeps the directions with sigma_j / sigma_1 >= this value.
#: CholeskyQR2 in FP32 is stable while the condition number stays below about u^(-1/2) = 4096.
TWO_STAGE_SIGMA_RATIO = 1.0 / 2000


def two_stage_svd(Z: torch.Tensor, sigma_ratio: float = TWO_STAGE_SIGMA_RATIO):
    """Thin SVD of one tall matrix Z (N, D) from matrix products only, in the dtype of Z.

    Stage 1: the eigendecomposition of Z^T Z = V Lambda V^T gives the spectrum and the leading
    subspace V_k (sigma_j / sigma_1 >= sigma_ratio). Q1 = Z V_k Lambda_k^(-1/2) is the first
    CholeskyQR pass, with its Gram factor taken from stage 1.
    Stage 2: one more CholeskyQR pass, Q1^T Q1 = R2^T R2, makes the basis orthonormal to working
    precision (CholeskyQR2). This is stable in FP32 while sigma_1 / sigma_k < u^(-1/2), about 4096.
    The SVD of the small factor R2 Lambda_k^(1/2) then gives U_k, sigma_k, and V_k accurately.
    Directions below sigma_ratio keep their stage-1 singular values (they lie below every retained rank).

    Four passes over the N rows: Z^T Z, Q1, Q1^T Q1, and U. Returns (U (N, k), S (D,), Vh (k, D), k, ok).
    ok is False when the Cholesky factor fails (then the caller falls back to the thin SVD).
    """
    lam, V = torch.linalg.eigh(Z.T @ Z)
    lam, V = lam.flip(0).clamp(min=0), V.flip(1)
    sigma1 = lam.sqrt()
    if not bool(torch.isfinite(sigma1).all()) or float(sigma1[0]) <= 0:
        return None, None, None, 0, False
    k = max(1, int((sigma1 >= sigma_ratio * sigma1[0]).sum()))
    Vk, sk = V[:, :k], sigma1[:k]
    Q1 = Z @ (Vk / sk)                                        # first pass: Z V_k Lambda_k^(-1/2)
    R2, info = torch.linalg.cholesky_ex(Q1.T @ Q1, upper=True)
    if int(info) != 0:
        return None, None, None, k, False
    Ur, Sk, Vrh = torch.linalg.svd(R2 * sk)                   # R2 diag(sigma_k), k x k
    eye = torch.eye(k, dtype=Z.dtype, device=Z.device)
    U = Q1 @ (torch.linalg.solve_triangular(R2, eye, upper=True) @ Ur)
    Vh = Vrh @ Vk.T
    S = torch.cat([Sk, sigma1[k:].to(Sk.dtype)])
    return U, S, Vh, k, True


def _two_stage_batch(work: torch.Tensor):
    """Two-stage decomposition per sample, padded to the shapes of the thin SVD.

    A sample whose Cholesky factor fails falls back to the thin SVD, so the result is never worse.
    Columns beyond k are zero. The rank rule never reaches them, because LRRX requires
    tau_rel >= TWO_STAGE_SIGMA_RATIO^2, so every retained direction has sigma_j / sigma_1 >= sigma_ratio.
    """
    B, N, D = work.shape
    U = work.new_zeros(B, N, D)
    S = work.new_zeros(B, D)
    Vh = work.new_zeros(B, D, D)
    ok = torch.ones(B, dtype=torch.bool, device=work.device)
    for h in range(B):
        Uh, Sh, Vhh, k, good = two_stage_svd(work[h])
        if good:
            U[h, :, :k], S[h], Vh[h, :k] = Uh, Sh, Vhh
        else:
            try:
                Ue, Se, Vhe = torch.linalg.svd(work[h], full_matrices=False)
                k = min(N, D)
                U[h, :, :k], S[h, :k], Vh[h, :k] = Ue, Se, Vhe
            except torch.linalg.LinAlgError:
                ok[h] = False
    return U, S, Vh, ok


class LowRankRXFunction(torch.autograd.Function):
    """u = s / r with s_i = N ||U_r(i,:)||^2, and the closed-form backward of Eq. 7.

    Inputs:  Z (B, N, D) centered mapped features, valid (B,) bool (False = degenerate).
    Outputs: u (B, N), rank (B,), status (B,), energy (B,), cond (B,).
    Only u is differentiable.
    """

    @staticmethod
    def forward(ctx, Z, valid, rho: float, tau_rel: float, eps: float, svd_dtype, decomposition: str = "svd"):
        B, N, _ = Z.shape
        work = Z.detach().to(svd_dtype or Z.dtype)
        u = Z.new_ones(B, N)
        rank = torch.zeros(B, dtype=torch.long, device=Z.device)
        status = torch.full((B,), int(Status.DEGENERATE), dtype=torch.long, device=Z.device)
        energy = torch.full((B,), float("nan"), dtype=torch.float64, device=Z.device)
        cond = torch.full((B,), float("nan"), dtype=torch.float64, device=Z.device)

        # Nonfinite inputs are numerical failures. Zero them so the decomposition can run.
        # A sum is nonfinite exactly when an entry is (RFF features are bounded, so it cannot overflow).
        finite = torch.isfinite(work.sum(dim=(1, 2)))
        if not bool(finite.all()):
            work = torch.where(finite[:, None, None], work, torch.zeros_like(work))
        if decomposition == "two_stage":
            U, S, Vh, svd_ok = _two_stage_batch(work)
        elif decomposition == "svd":
            U, S, Vh, svd_ok = _thin_svd(work)
        else:
            raise ValueError("decomposition must be 'svd' or 'two_stage'")
        for h in range(B):
            if not bool(valid[h]):
                continue
            if not (bool(finite[h]) and bool(svd_ok[h])):
                status[h] = int(Status.FAILURE)
                u[h] = float("nan")
                continue
            if not (torch.isfinite(S[h]).all() and torch.isfinite(Vh[h]).all()):   # U is checked through s
                status[h] = int(Status.FAILURE)
                u[h] = float("nan")
                continue
            r, e, c = select_rank(S[h], N, rho, tau_rel, eps)
            if r == 0:
                status[h] = int(Status.FAILURE)
                u[h] = float("nan")
                continue
            s = N * (U[h, :, :r] ** 2).sum(dim=1)
            if not torch.isfinite(s).all():
                status[h] = int(Status.FAILURE)
                u[h] = float("nan")
                continue
            u[h] = (s / r).to(Z.dtype)
            rank[h], status[h], energy[h], cond[h] = r, int(Status.VALID), e, c

        ctx.save_for_backward(U, S, Vh, rank, status)
        ctx.n_positions = N
        ctx.mark_non_differentiable(rank, status, energy, cond)
        return u, rank, status, energy, cond

    @staticmethod
    def backward(ctx, grad_u, *unused):
        U, S, Vh, rank, status = ctx.saved_tensors
        N = ctx.n_positions
        grad_Z = torch.zeros(U.shape[0], N, Vh.shape[-1], dtype=grad_u.dtype, device=grad_u.device)
        for h in range(U.shape[0]):
            r = int(rank[h])
            if int(status[h]) != Status.VALID or r == 0:
                continue  # zero RX-localization gradient for degenerate or failed samples
            Ur, Sr, Vr_T = U[h, :, :r], S[h, :r], Vh[h, :r, :]
            g = grad_u[h].to(Ur.dtype) / r                  # dL/ds = r^-1 dL/du
            K = g[:, None] * Ur                              # G U_r without forming G
            B_ = Ur.T @ K                                    # U_r^T G U_r
            grad = 2 * N * ((K - Ur @ B_) / Sr) @ Vr_T       # Eq. 7
            grad_Z[h] = grad.to(grad_u.dtype)
        return grad_Z, None, None, None, None, None, None


def frozen_basis_scores(Z: torch.Tensor, V_r: torch.Tensor) -> torch.Tensor:
    """Reference implementation of Eq. 5 with a fixed basis V_r (for tests).

    Autograd through this function gives Eq. 6 exactly. Z: (N, D), V_r: (D, r). Returns s: (N,).
    """
    N = Z.shape[0]
    Q = Z @ V_r
    A = Q.T @ Q / N
    return torch.einsum("ij,ij->i", Q, torch.linalg.solve(A, Q.T).T)


@dataclass
class LRRXOutput:
    u: torch.Tensor        # (B, N) normalized response, mean one (NaN on failure)
    eta_v: torch.Tensor    # (B,) relative variation, differentiable (used by L_var)
    rank: torch.Tensor     # (B,)
    status: torch.Tensor   # (B,) values of Status
    energy: torch.Tensor   # (B,) achieved energy rho_hat
    cond: torch.Tensor     # (B,) retained condition number lambda_1 / lambda_r


class LRRX(nn.Module):
    """RFF map, centering, and adaptive low-rank RX scoring for position-wise features (B, N, d).

    decomposition: "svd" (thin SVD of Z, the reference) or "two_stage" (Z^T Z eigendecomposition and
    CholeskyQR2, matrix products only, same outputs and backward).
    """

    def __init__(self, in_dim: int, num_features: int, rho: float = 0.9999, tau_rel: float = 1e-4,
                 eps: float = FP32_EPS, svd_dtype: torch.dtype | None = None, decomposition: str = "svd"):
        super().__init__()
        if decomposition not in ("svd", "two_stage"):
            raise ValueError("decomposition must be 'svd' or 'two_stage'")
        if decomposition == "two_stage" and tau_rel < TWO_STAGE_SIGMA_RATIO ** 2:
            raise ValueError("two_stage needs tau_rel >= TWO_STAGE_SIGMA_RATIO**2 (2.5e-7)")
        self.rff = RFFMap(in_dim, num_features)
        self.rho, self.tau_rel, self.eps, self.svd_dtype = rho, tau_rel, eps, svd_dtype
        self.decomposition = decomposition

    def forward(self, features: torch.Tensor) -> LRRXOutput:
        Phi = self.rff(features)                                   # Eq. 2
        Z = Phi - Phi.mean(dim=1, keepdim=True)                    # Eq. 3, Z = H Phi
        eta_v = Z.pow(2).sum(dim=(1, 2)) / Phi.pow(2).sum(dim=(1, 2))
        valid = eta_v.detach() > self.eps
        u, rank, status, energy, cond = LowRankRXFunction.apply(
            Z, valid, self.rho, self.tau_rel, self.eps, self.svd_dtype, self.decomposition)
        return LRRXOutput(u, eta_v, rank, status, energy, cond)


def flatten_positions(x: torch.Tensor) -> torch.Tensor:
    """(B, d, S_1, ..., S_q) -> (B, N, d), as in Eq. 1. Works for q = 1, 2, 3."""
    return x.flatten(start_dim=2).transpose(1, 2)


def unflatten_positions(u: torch.Tensor, grid: tuple[int, ...]) -> torch.Tensor:
    """(B, N) -> (B, S_1, ..., S_q)."""
    return u.reshape(u.shape[0], *grid)
