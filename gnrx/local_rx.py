"""RX of every position against a window of the image that contains it."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

PIXEL_RIDGE = float(os.environ.get("GNRX_PIXEL_RIDGE", 0.03))      # the ridge of the RX on the input (train_gnrx_base.PIXEL_RIDGE)


def _box_mean(v: torch.Tensor, win: int) -> torch.Tensor:
    """Mean of every win x win window (stride 1) by an integral image: (..., H, W) -> (..., H-win+1, W-win+1)."""
    I = F.pad(v.cumsum(-2).cumsum(-1), (1, 0, 1, 0))
    return (I[..., win:, win:] - I[..., :-win, win:] - I[..., win:, :-win] + I[..., :-win, :-win]) / (win * win)


def _box_mean_direct(v: torch.Tensor, win: int) -> torch.Tensor:
    """As _box_mean, but every window is summed directly (two 1-D average poolings, no running totals over the
    image), so float32 keeps the digits of small local variances: (..., H, W) -> (..., H-win+1, W-win+1)."""
    lead, (H, W) = v.shape[:-2], v.shape[-2:]
    v = F.avg_pool2d(v.reshape(-1, 1, H, W), (1, win), stride=1)
    v = F.avg_pool2d(v, (win, 1), stride=1)
    return v.reshape(*lead, H - win + 1, W - win + 1)


def local_rx(x: torch.Tensor, win: int = 64, ridge: float = PIXEL_RIDGE, precision: str = "auto") -> torch.Tensor:
    """RX of every pixel against a win x win window of the image that contains it: the window centered on the
    pixel, shifted inside the image near the border (no reflection). For an image of side win this is exactly the
    in-crop RX of training. Shrinkage as in_crop_rx. x (B, c, H, W) -> u (B, H, W), mean about 1.
    The window moments are computed in float64 from values centered by the image mean: with float32 sums of the
    raw values, E[x x^T] - m m^T loses most of its digits on dark, low-contrast images (catastrophic cancellation;
    on calm sea the variance is about 1e-3 of m^2), which gave errors of 4% (median) in 64 x 64 windows and over 100%
    in 256 x 256 windows before this was fixed (Nov. 2026).
    precision: "float64" (integral images in float64; exact, the reference), "float32" (each window summed directly
    in float32: less than half the memory; median relative difference to float64 about 1e-6, at most a few percent
    on rare, nearly constant pixels), or "auto" (default): float64 on the CPU, float32 on a GPU, where memory is
    the limit. The environment variable GNRX_LOCAL_RX_PRECISION overrides "auto"."""
    B, c, H, W = x.shape
    if win >= H and win >= W:                     # one window = the whole image: the in-crop RX of training
        from train_gnrx_base import in_crop_rx
        return in_crop_rx(x.float(), ridge).view(B, H, W).to(x.dtype)
    if precision == "auto":
        precision = os.environ.get("GNRX_LOCAL_RX_PRECISION") or ("float64" if x.device.type == "cpu" else "float32")
    if precision not in ("float64", "float32"):
        raise ValueError(f"precision must be float64, float32 or auto, not {precision}")
    xd = x.double() if precision == "float64" else x.float()
    box = _box_mean if precision == "float64" else _box_mean_direct
    xd = xd - xd.mean((2, 3), keepdim=True)                                         # RX is shift invariant
    m = box(xd, win)                                                               # (B, c, H-win+1, W-win+1)
    outer = (xd[:, :, None] * xd[:, None]).reshape(B, c * c, H, W)
    s2 = box(outer, win)
    iy = (torch.arange(H, device=x.device) - win // 2).clamp(0, H - win)          # top-left of each pixel's window
    ix = (torch.arange(W, device=x.device) - win // 2).clamp(0, W - win)
    m = m[:, :, iy][:, :, :, ix]                                                   # (B, c, H, W)
    s2 = s2[:, :, iy][:, :, :, ix].reshape(B, c, c, H, W)
    C = (s2 - m[:, :, None] * m[:, None]).permute(0, 3, 4, 1, 2)                     # (B, H, W, c, c)
    lam = ridge * C.diagonal(dim1=-2, dim2=-1).mean(-1)
    C = C + lam[..., None, None] * torch.eye(c, device=x.device, dtype=C.dtype)
    z = (xd - m).permute(0, 2, 3, 1)
    return ((z * torch.linalg.solve(C, z[..., None])[..., 0]).sum(-1) / c).to(x.dtype)
