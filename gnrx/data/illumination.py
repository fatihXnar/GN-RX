"""Smooth illumination fields from Perlin noise, for crops of the texture sources (Data/Synthetic).

The field p is Perlin gradient noise with few octaves, scaled to [-1, 1]. Light scales reflectance, so the
field is applied as a multiplicative gain that is the same on every channel (white light):

    x' = x * (1 + a * p),    a = gain amplitude, |a| < 1.

Order in the generator: anomaly first, then illumination, then sensor noise. The anomaly is then lit by
the same field as its surroundings, so an unlit anomaly cannot become a shortcut.

The lattice cell (in pixels) sets how slowly the light varies. Only the variation inside a crop matters:
LRRX and RX center each crop and do not change under a constant gain. Median range of p inside a 64 x 64
crop: 1.31 (cell 32), 0.99 (cell 64), 0.65 (cell 128), 0.34 (cell 256). Cell 256 is almost a constant gain
on such a crop. The default cell of 64 gives a gentle gradient or a soft bright patch, not a ripple. One or two octaves keep the field much
smoother than the material texture. A random lattice offset keeps the lattice independent of the crop grid.

Two modes:
  per crop   illumination_field((64, 64), cfg, gen) for every crop.
  per source illumination_field((768, 768), cfg, gen) once, then crop it with the texture (same window),
             so neighboring crops of one source share coherent light.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

#: Bound of 2D Perlin noise with unit gradients: |p| <= sqrt(2) / 2.
_PERLIN_2D_BOUND = math.sqrt(0.5)


@dataclass
class IlluminationConfig:
    cell: float = 64.0                        # lattice cell of the first octave, in pixels (64: about a 1.0 range of p in a 64 x 64 crop)
    octaves: int = 1                          # 1 or 2 keeps the field smooth
    persistence: float = 0.5                  # amplitude ratio between octaves (lacunarity 2)
    gain: tuple[float, float] = (0.1, 0.3)    # range of a, drawn uniformly per field


def _fade(t: torch.Tensor) -> torch.Tensor:
    """Quintic fade 6t^5 - 15t^4 + 10t^3 (continuous first and second derivatives)."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin_2d(shape: tuple[int, int], cell: float, generator: torch.Generator | None = None,
              offset: tuple[float, float] | None = None) -> torch.Tensor:
    """One octave of 2D Perlin gradient noise, (H, W) in [-1, 1].

    Gradients are random unit vectors (uniform angle). The lattice is shifted by a random offset in
    [0, cell) along each axis, unless `offset` (in cells) is given.
    """
    if cell <= 0:
        raise ValueError("cell must be positive")
    H, W = shape
    if offset is None:
        offset = tuple(float(v) for v in torch.rand(2, generator=generator))
    y = torch.arange(H, dtype=torch.float64) / cell + offset[0]
    x = torch.arange(W, dtype=torch.float64) / cell + offset[1]
    y0, x0 = y.floor(), x.floor()
    gh, gw = int(y0[-1]) - int(y0[0]) + 2, int(x0[-1]) - int(x0[0]) + 2
    angle = 2 * math.pi * torch.rand(gh, gw, generator=generator, dtype=torch.float64)
    grad = torch.stack([angle.sin(), angle.cos()], dim=-1)          # (gh, gw, 2): (gy, gx)
    iy, ix = (y0 - y0[0]).long(), (x0 - x0[0]).long()
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]

    def dot(dy: int, dx: int) -> torch.Tensor:
        g = grad[iy[:, None] + dy, ix[None, :] + dx]                # (H, W, 2)
        return g[..., 0] * (fy - dy) + g[..., 1] * (fx - dx)

    uy, ux = _fade(fy), _fade(fx)
    top = dot(0, 0) + ux * (dot(0, 1) - dot(0, 0))
    bottom = dot(1, 0) + ux * (dot(1, 1) - dot(1, 0))
    p = top + uy * (bottom - top)
    return (p / _PERLIN_2D_BOUND).clamp(-1.0, 1.0).float()


def fractal_perlin_2d(shape: tuple[int, int], cell: float, octaves: int = 1, persistence: float = 0.5,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Sum of `octaves` Perlin octaves (cell halves, amplitude times persistence), scaled to [-1, 1]."""
    if octaves < 1:
        raise ValueError("octaves must be at least 1")
    total = torch.zeros(shape)
    norm = 0.0
    for k in range(octaves):
        amp = persistence ** k
        total += amp * perlin_2d(shape, cell / 2 ** k, generator)
        norm += amp
    return total / norm


def illumination_field(shape: tuple[int, int], cfg: IlluminationConfig = IlluminationConfig(),
                       generator: torch.Generator | None = None) -> tuple[torch.Tensor, float]:
    """Returns (p (H, W) in [-1, 1], gain a). The gain is drawn uniformly from cfg.gain."""
    lo, hi = cfg.gain
    if not 0 <= lo <= hi < 1:
        raise ValueError("gain range must satisfy 0 <= low <= high < 1")
    p = fractal_perlin_2d(shape, cfg.cell, cfg.octaves, cfg.persistence, generator)
    a = lo + (hi - lo) * float(torch.rand((), generator=generator))
    return p, a


def illuminate(x: torch.Tensor, field: torch.Tensor, gain: float) -> torch.Tensor:
    """x (..., C, H, W) nonnegative intensities, field (H, W) in [-1, 1] -> x * (1 + gain * field).

    The same gain map multiplies every channel. No clipping is applied.
    """
    if field.shape != x.shape[-2:]:
        raise ValueError("field must match the spatial shape of x")
    return x * (1.0 + gain * field.to(x.dtype))
