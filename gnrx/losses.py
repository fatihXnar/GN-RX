"""Per-sample loss terms and the unified objective (Eqs. 10-12 and Appendix C).

Every per-sample term returns a (B,) tensor. Weights and validity flags are detached.
A component with no active sample is logged as NaN, never as zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F_

from .masking import masked_rec_loss
from .model import ModelOutput, log1mexp


def rec_loss(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """L_rec = (NC)^-1 ||g(F) - X||_F^2."""
    return (x_hat - x).pow(2).flatten(1).mean(dim=1)


def var_loss(eta_v: torch.Tensor, eta0: torch.Tensor | float, eps: float) -> torch.Tensor:
    """L_var = [log((eta_v + eps) / eta0)]^2."""
    return torch.log((eta_v + eps) / eta0).pow(2)


def d_loc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """N^-1 sum_i |a_i - b_i| for mean-one profiles. Equals twice the TV distance."""
    return (a - b).abs().flatten(1).mean(dim=1)


def tv_loss(u: torch.Tensor, spacing: tuple[float, ...] | None = None) -> torch.Tensor:
    """Eq. (app_tv): mean absolute neighbor difference along each grid axis, averaged over axes.

    u: (B, S_1, ..., S_q). Axes of length one are skipped.
    """
    q = u.dim() - 1
    spacing = spacing or (1.0,) * q
    terms = []
    for k in range(q):
        if u.shape[k + 1] < 2:
            continue
        diff = torch.diff(u, dim=k + 1).abs().flatten(1).mean(dim=1)
        terms.append(diff / spacing[k])
    return torch.stack(terms).mean(dim=0)


PIXEL_EPS = 1e-4


def pixel_loss(log_P: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """0.5 (BCE + soft Dice) per sample, from log P (no clipping): the pixel loss of every labeled model."""
    return 0.5 * (position_bce(log_P, log1mexp(log_P), y) + dice_loss(log_P.exp(), y, PIXEL_EPS))


def tv2d(P: torch.Tensor) -> torch.Tensor:
    """Anisotropic total variation of a probability map (B, H, W) per sample."""
    return 0.5 * ((P[:, 1:] - P[:, :-1]).abs().flatten(1).mean(1) + (P[:, :, 1:] - P[:, :, :-1]).abs().flatten(1).mean(1))


def presence_bce(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F_.binary_cross_entropy_with_logits(logit, target.float(), reduction="none")


def position_bce(log_P: torch.Tensor, log_1mP: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean position-wise BCE from log P and log(1 - P), which avoids clipping."""
    y = y.float()
    return -(y * log_P + (1 - y) * log_1mP).flatten(1).mean(dim=1)


def dice_loss(P: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """1 - (2 sum P y + eps) / (sum P + sum y + eps). An empty mask with P near 0 gives a loss near 0."""
    P, y = P.flatten(1), y.flatten(1).float()
    return 1 - (2 * (P * y).sum(dim=1) + eps) / (P.sum(dim=1) + y.sum(dim=1) + eps)


def avg_w(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_h w_h x_h / max(1, sum_h w_h). Inactive samples (w = 0) contribute nothing, even if x is NaN."""
    w = w.detach().to(x.dtype)
    x = torch.where(w > 0, x, torch.zeros_like(x))
    return (w * x).sum() / w.sum().clamp(min=1.0)


@dataclass
class LossWeights:
    rec: float = 1.0
    var: float = 0.1
    tv: float = 0.01


def unified_objective(out: ModelOutput, x: torch.Tensor, x_hat: torch.Tensor, eta0: torch.Tensor,
                      eps: float, delta: torch.Tensor, y: torch.Tensor | None = None,
                      q_bar: torch.Tensor | None = None, pi: torch.Tensor | None = None,
                      weights: LossWeights = LossWeights(),
                      rec_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """Eq. (12).

    delta: (B,) bool, True for samples used with their mask (delta_h^lab).
    y:     (B, *S) masks. Required if any delta is True.
    q_bar, pi: teacher targets (B,), (B, N). Required if any delta is False.
    rec_mask: (B, *S) hidden positions. x_hat is then predicted from the masked input and L_rec
        is the error at the hidden positions. None gives plain reconstruction (ablation).
    """
    B = x.shape[0]
    N = out.u[0].numel()
    delta = delta.to(x.device)
    lab = delta.float()
    unl = 1.0 - lab
    m = out.m.float()
    u_flat = out.u.flatten(1)
    u_safe = torch.where(out.m[:, None], u_flat, torch.ones_like(u_flat))  # never propagate NaN

    L_rec = rec_loss(x_hat, x) if rec_mask is None else masked_rec_loss(x_hat, x, rec_mask)
    L_var = var_loss(out.lrrx.eta_v, eta0, eps)
    zeros = x.new_zeros(B)

    # Unlabeled samples (Eq. 10)
    L_u = zeros
    if bool((~delta).any()):
        L_u = presence_bce(out.presence_logit, q_bar) + m * q_bar * d_loc(u_safe, N * pi)

    # Labeled samples (Eq. 11)
    L_sup, z = zeros, zeros
    if bool(delta.any()):
        z = (y.flatten(1).sum(dim=1) > 0).float()
        y_sum = y.flatten(1).sum(dim=1, keepdim=True).float()
        pi_y = y.flatten(1).float() / y_sum.clamp(min=1.0)
        L_sup = (presence_bce(out.presence_logit, z)
                 + 0.5 * (position_bce(out.log_P, out.log_1mP, y) + dice_loss(out.P, y, eps))
                 + m * z * d_loc(u_safe, N * pi_y))
        L_sup = torch.where(delta, L_sup, zeros)

    omega = lab * z + unl * (q_bar if q_bar is not None else zeros)
    L_tv = tv_loss(torch.where(out.m.view(-1, *[1] * (out.u.dim() - 1)), out.u, torch.ones_like(out.u)))

    ones = torch.ones_like(lab)
    terms = {
        "rec": avg_w(L_rec, ones),
        "var": avg_w(L_var, ones),
        "u": avg_w(L_u, unl),
        "tv": avg_w(L_tv, m * omega),
        "sup": avg_w(L_sup, lab),
    }
    total = (weights.rec * terms["rec"] + weights.var * terms["var"] + terms["u"]
             + weights.tv * terms["tv"] + terms["sup"])

    active = {"rec": B, "var": B, "u": float(unl.sum()), "tv": float((m * omega).sum()), "sup": float(lab.sum())}
    log = {k: (v.item() if active[k] > 0 else float("nan")) for k, v in terms.items()}
    log["total"] = total.item()
    return total, log
