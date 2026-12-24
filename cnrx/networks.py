"""Resolution-preserving encoder, training-only decoder, and presence head for q = 1, 2, 3.

All convolutions use stride 1 and shape-preserving reflect padding. There is no pooling and no
BatchNorm, because BatchNorm couples the samples of a batch. GroupNorm normalizes within each sample.
Reflect padding avoids artificial border features, which LRRX would otherwise score as anomalies.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

_CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}


@dataclass
class NetConfig:
    q: int = 2                                  # number of grid axes
    in_channels: int = 3                        # C
    feature_dim: int = 8                        # d
    widths: tuple[int, ...] = (32, 32)          # hidden widths of the encoder (lightweight design, Sec. III-A)
    kernels: tuple[int, ...] = (5, 3)           # kernel sizes, then a final 1x1 to d
    groups: int = 8                             # GroupNorm groups (0 disables normalization)
    presence_hidden: int = 32
    presence_pool: str = "mean_max"             # "mean_max" (Eq. 9) or "mean" (ablation)


def _block(q: int, c_in: int, c_out: int, k: int, groups: int) -> nn.Sequential:
    layers: list[nn.Module] = [_CONV[q](c_in, c_out, k, padding=k // 2, padding_mode="reflect")]
    if groups:
        layers.append(nn.GroupNorm(min(groups, c_out), c_out))
    layers.append(nn.GELU())
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """f_theta: (B, C, *S) -> (B, d, *S)."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        if len(cfg.widths) != len(cfg.kernels):
            raise ValueError("widths and kernels must have the same length")
        blocks, c = [], cfg.in_channels
        for w, k in zip(cfg.widths, cfg.kernels):
            blocks.append(_block(cfg.q, c, w, k, cfg.groups))
            c = w
        blocks.append(_CONV[cfg.q](c, cfg.feature_dim, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    """g_psi: (B, d, *S) -> (B, C, *S). Mirror of the encoder. Training only."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        blocks, c = [], cfg.feature_dim
        for w, k in zip(reversed(cfg.widths), reversed(cfg.kernels)):
            blocks.append(_block(cfg.q, c, w, k, cfg.groups))
            c = w
        blocks.append(_CONV[cfg.q](c, cfg.in_channels, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f)


class PresenceHead(nn.Module):
    """c_omega(pool(F)): mean and max of the uncentered features over positions -> presence logit (B,)."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        if cfg.presence_pool not in ("mean", "mean_max"):
            raise ValueError("presence_pool must be 'mean' or 'mean_max'")
        self.pool = cfg.presence_pool
        width = cfg.feature_dim * (2 if self.pool == "mean_max" else 1)
        self.mlp = nn.Sequential(nn.Linear(width, cfg.presence_hidden), nn.GELU(),
                                 nn.Linear(cfg.presence_hidden, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        f = f.flatten(2)
        pooled = f.mean(dim=2)
        if self.pool == "mean_max":
            pooled = torch.cat([pooled, f.amax(dim=2)], dim=1)
        return self.mlp(pooled).squeeze(-1)
