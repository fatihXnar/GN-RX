"""Fixed random Fourier feature (RFF) map, Section III-B and Appendix D of the paper.

Phi = sqrt(2/D) * cos(F W^T + 1 b^T), with w_j ~ N(0, sigma^-2 I) and b_j ~ U(0, 2*pi).
The bandwidth sigma is the median positive pairwise distance of warm-up features.
After initialization, sigma, W, and b stay fixed. They are buffers, not parameters.
"""
from __future__ import annotations

import math

import torch
from torch import nn


@torch.no_grad()
def estimate_bandwidth(features: torch.Tensor, num_pairs: int = 100_000,
                       generator: torch.Generator | None = None) -> float:
    """Median of strictly positive pairwise distances (Eq. 25).

    features: (M, d) sample of warm-up encoder features.
    Random pairs are used so that no M x M distance matrix is formed.
    Raises ValueError if no positive distance exists (collapsed warm-up features).
    """
    x = features.reshape(-1, features.shape[-1]).double()
    m = x.shape[0]
    if m < 2:
        raise ValueError("Need at least two feature vectors to estimate the bandwidth.")
    i = torch.randint(0, m, (num_pairs,), generator=generator, device=x.device)
    j = torch.randint(0, m, (num_pairs,), generator=generator, device=x.device)
    dist = (x[i] - x[j]).norm(dim=1)
    dist = dist[dist > 0]
    if dist.numel() == 0:
        raise ValueError("All sampled distances are zero. The warm-up features have collapsed.")
    return float(dist.median())


class RFFMap(nn.Module):
    """Fixed random cosine features approximating the Gaussian kernel exp(-||x-y||^2 / (2 sigma^2))."""

    def __init__(self, in_dim: int, num_features: int):
        super().__init__()
        self.in_dim = in_dim
        self.num_features = num_features
        self.register_buffer("W", torch.zeros(num_features, in_dim))
        self.register_buffer("b", torch.zeros(num_features))
        self.register_buffer("sigma", torch.tensor(float("nan")))
        self.register_buffer("seed", torch.tensor(-1, dtype=torch.long))

    @property
    def initialized(self) -> bool:
        return bool(torch.isfinite(self.sigma))

    @torch.no_grad()
    def initialize(self, warmup_features: torch.Tensor, seed: int, num_pairs: int = 100_000,
                   scale: float = 1.0) -> None:
        """Set sigma = scale * median distance (Eq. 25, scale = 1), then sample W and b once."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        sigma = scale * estimate_bandwidth(warmup_features.detach().cpu(), num_pairs=num_pairs, generator=gen)
        W = torch.randn(self.num_features, self.in_dim, generator=gen, dtype=torch.float64) / sigma
        b = torch.rand(self.num_features, generator=gen, dtype=torch.float64) * (2 * math.pi)
        self.W.copy_(W.to(self.W))
        self.b.copy_(b.to(self.b))
        self.sigma.fill_(sigma)
        self.seed.fill_(seed)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (..., N, d) -> Phi: (..., N, D). Differentiable with respect to the features."""
        if not self.initialized:
            raise RuntimeError("RFFMap is not initialized. Call initialize() after the reconstruction warm-up.")
        W = self.W.to(features.dtype)
        b = self.b.to(features.dtype)
        return math.sqrt(2.0 / self.num_features) * torch.cos(features @ W.T + b)
