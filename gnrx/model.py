"""Full model: encoder -> LRRX localization, global presence branch, calibration (Eq. 9).

Inference outputs:
  u  (B, *S) normalized LRRX response (Eq. 8), mean one for a valid sample
  q  (B,)    presence probability
  g  (B,)    soft presence gate, g = eps + (1 - eps) q. A confidently wrong q (a ship sample with
             q near 0) then still ranks its positions by u instead of setting them all to 0.
  P  (B, *S) calibrated position-wise probability, P = g * sigmoid(a log(1 + u) - t)
  A  (B, *S) zero-label relative score, A = g * u
The decoder is used only during training (L_rec and the teacher).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F_
from torch import nn

from .layer import FP32_EPS, LRRX, LRRXOutput, Status, flatten_positions, unflatten_positions
from .networks import Decoder, Encoder, NetConfig, PresenceHead


#: Floor of the soft presence gate g = eps + (1 - eps) q for new models. Checkpoints saved before the
#: gate load with 0 (g = q), so their scores do not change.
GATE_EPS = 0.05


def log_gate(presence_logit: torch.Tensor, gate_eps: float) -> torch.Tensor:
    """log(eps + (1 - eps) sigmoid(logit)), computed stably. gate_eps = 0 gives log q."""
    log_q = F_.logsigmoid(presence_logit)
    if gate_eps <= 0:
        return log_q
    return torch.logaddexp(torch.full_like(log_q, math.log(gate_eps)), math.log1p(-gate_eps) + log_q)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, computed stably."""
    x = x.clamp(max=-1e-7)
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


@dataclass
class ModelOutput:
    features: torch.Tensor      # (B, d, *S)
    u: torch.Tensor             # (B, *S)
    presence_logit: torch.Tensor  # (B,)
    log_P: torch.Tensor         # (B, *S)
    lrrx: LRRXOutput
    log_g: torch.Tensor | None = None   # (B,) log of the soft presence gate (None: g = q)

    @property
    def q(self) -> torch.Tensor:
        return torch.sigmoid(self.presence_logit)

    @property
    def g(self) -> torch.Tensor:
        """Soft presence gate g = eps + (1 - eps) q."""
        return self.q if self.log_g is None else self.log_g.exp()

    @property
    def P(self) -> torch.Tensor:
        return self.log_P.exp()

    @property
    def A(self) -> torch.Tensor:
        return self.g.view(-1, *[1] * (self.u.dim() - 1)) * self.u

    @property
    def log_1mP(self) -> torch.Tensor:
        return log1mexp(self.log_P)

    @property
    def m(self) -> torch.Tensor:
        """Valid nondegenerate LRRX response (m_h)."""
        return self.lrrx.status == int(Status.VALID)


class NeuralLRRX(nn.Module):
    def __init__(self, net: NetConfig, num_features: int = 16, rho: float = 0.9999,
                 tau_rel: float = 1e-4, eps: float = FP32_EPS, svd_dtype: torch.dtype | None = None,
                 decomposition: str = "svd", gate_eps: float = GATE_EPS):
        super().__init__()
        if not 0 <= gate_eps < 1:
            raise ValueError("gate_eps must be in [0, 1)")
        if num_features < 2 * net.feature_dim:
            warnings.warn(f"D = {num_features} < 2d = {2 * net.feature_dim}: the random feature map compresses the "
                          "features instead of expanding them (Section III-B).", stacklevel=2)
        self.net_cfg = net
        self.gate_eps = float(gate_eps)
        self.encoder = Encoder(net)
        self.decoder = Decoder(net)
        self.presence = PresenceHead(net)
        self.lrrx = LRRX(net.feature_dim, num_features, rho, tau_rel, eps, svd_dtype, decomposition)
        self.a0 = nn.Parameter(torch.zeros(()))           # a = exp(a0) > 0
        self.t = nn.Parameter(torch.tensor(math.log(2.0) + 2.0))  # background (u near 1) starts with P near 0.07 q
        self.register_buffer("eta0", torch.tensor(float("nan")))

    @property
    def eps(self) -> float:
        return self.lrrx.eps

    def forward(self, x: torch.Tensor) -> ModelOutput:
        feats = self.encoder(x)
        grid = tuple(x.shape[2:])
        out = self.lrrx(flatten_positions(feats))
        u = unflatten_positions(out.u, grid)
        logit = self.presence(feats)
        cal = torch.exp(self.a0) * torch.log1p(u) - self.t
        log_g = log_gate(logit, self.gate_eps)
        log_P = log_g.view(-1, *[1] * len(grid)) + F_.logsigmoid(cal)
        return ModelOutput(feats, u, logit, log_P, out, log_g)

    def reconstruct(self, feats: torch.Tensor) -> torch.Tensor:
        return self.decoder(feats)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        o = self.forward(x)
        return {"u": o.u, "q": o.q, "g": o.g, "P": o.P, "A": o.A, "rank": o.lrrx.rank, "status": o.lrrx.status}
