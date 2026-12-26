"""Controls for the LRRX head: a pointwise prediction head, a compact U-Net, and local (dual-window) RX.

  PointwiseModel  LRRX with the RX layer replaced by a small 1x1 convolutional head. Same encoder,
                  decoder, presence head, and objective, but no global covariance statistics.
  CompactUNet     a conventional encoder-decoder segmentation network with downsampling, transposed
                  convolutions, and skip connections. It sees spatial context through depth.
  local_rx        classical RX with a local background model. For every position, the mean and the
                  covariance come from an outer window minus an inner guard window. Box sums make it
                  O(N C^2) per input, plus one C x C solve per position.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .model import GATE_EPS, log_gate
from .networks import Decoder, Encoder, NetConfig, PresenceHead


class PointwiseModel(nn.Module):
    """LRRX with the RX layer replaced by a pointwise 1x1 head d -> hidden -> 1.

    The encoder, decoder (training only), and presence head are the same as in NeuralLRRX. The head
    gives a position logit l. Its counterpart of u is the mean-one map m = N softplus(l) / sum softplus(l),
    and P = g sigmoid(l), with the same soft presence gate g as LRRX. Each position is scored from its own feature only, without covariance statistics.
    """

    def __init__(self, cfg: NetConfig, hidden: int = 32, gate_eps: float = GATE_EPS):
        super().__init__()
        self.cfg, self.gate_eps = cfg, float(gate_eps)
        self.encoder, self.decoder = Encoder(cfg), Decoder(cfg)
        self.presence = PresenceHead(cfg)
        self.head = nn.Sequential(nn.Conv2d(cfg.feature_dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Position logits (B, H, W)."""
        return self.head(self.encoder(x))[:, 0]

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.encoder(x)
        l = self.head(f)[:, 0]
        s = F.softplus(l)
        m = s / s.flatten(1).mean(dim=1).clamp(min=1e-12).view(-1, 1, 1)
        q_logit = self.presence(f)
        log_g = log_gate(q_logit, self.gate_eps)
        log_P = log_g.view(-1, 1, 1) + F.logsigmoid(l)
        return {"logit": l, "m": m, "presence_logit": q_logit, "log_P": log_P, "q": torch.sigmoid(q_logit),
                "g": log_g.exp()}


def _double_conv(c_in: int, c_out: int, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="reflect"),
                         nn.GroupNorm(math.gcd(groups, c_out), c_out), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1, padding_mode="reflect"),
                         nn.GroupNorm(math.gcd(groups, c_out), c_out), nn.GELU())


class CompactUNet(nn.Module):
    """Three resolution levels with widths w, 2w, 4w and a 8w bottleneck (Ronneberger et al., 2015)."""

    def __init__(self, in_channels: int = 3, width: int = 16):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.down = nn.ModuleList([_double_conv(in_channels, w[0]), _double_conv(w[0], w[1]),
                                   _double_conv(w[1], w[2])])
        self.bottom = _double_conv(w[2], w[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[3], w[2], 2, stride=2),
                                 nn.ConvTranspose2d(w[2], w[1], 2, stride=2),
                                 nn.ConvTranspose2d(w[1], w[0], 2, stride=2)])
        self.merge = nn.ModuleList([_double_conv(2 * w[2], w[2]), _double_conv(2 * w[1], w[1]),
                                    _double_conv(2 * w[0], w[0])])
        self.out = nn.Conv2d(w[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Position logits (B, H, W). H and W must be divisible by 8."""
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            x = merge(torch.cat([up(x), skip], dim=1))
        return self.out(x)[:, 0]


def _box_sum(x: torch.Tensor, size: int) -> torch.Tensor:
    """Sum over a size x size window centered at each position, with reflected borders. x: (B, K, H, W)."""
    p = size // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="reflect"), size, stride=1) * (size * size)


@torch.no_grad()
def local_rx(x: torch.Tensor, outer: int = 15, guard: int = 5, ridge: float = 1e-3) -> torch.Tensor:
    """Dual-window RX. x: (B, C, H, W) -> (B, H, W).

    The background of each position is the outer window without the guard window, so a target of up
    to about the guard size does not enter its own background estimate.
    """
    if guard >= outer or outer % 2 == 0 or guard % 2 == 0:
        raise ValueError("need odd window sizes with guard < outer")
    B, C, H, W = x.shape
    x = x.double()
    outer_products = (x[:, :, None] * x[:, None]).reshape(B, C * C, H, W)
    n = outer * outer - guard * guard
    s1 = (_box_sum(x, outer) - _box_sum(x, guard)) / n
    s2 = (_box_sum(outer_products, outer) - _box_sum(outer_products, guard)) / n
    mean = s1.permute(0, 2, 3, 1)                                         # (B, H, W, C)
    cov = s2.permute(0, 2, 3, 1).reshape(B, H, W, C, C) - mean[..., :, None] * mean[..., None, :]
    lam = ridge * cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)
    cov = cov + lam[..., None, None] * torch.eye(C, dtype=cov.dtype, device=cov.device)
    z = x.permute(0, 2, 3, 1) - mean
    return (z * torch.linalg.solve(cov, z[..., None])[..., 0]).sum(-1).float()
