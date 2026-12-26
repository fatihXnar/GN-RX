"""Masked reconstruction for L_rec and the teacher.

The grid is split into cubic cells of side k. During training, each cell is hidden with
probability 1 / 2^q and the decoder must predict the hidden positions from their context.
At teacher inference, the cells are split into 2^q disjoint sets by the parity of their cell
index along each axis. One pass hides one set, so every position is predicted exactly once
without being seen. With several cell sizes, the residual maps are averaged over the sizes.
This follows reconstruction by inpainting (RIAD, Zavrtanik et al., 2021).
"""
from __future__ import annotations

import torch


def _cell_index(grid: tuple[int, ...], k: int, device) -> list[torch.Tensor]:
    """Cell coordinate of every position along each axis, broadcastable to the grid."""
    q = len(grid)
    out = []
    for axis, n in enumerate(grid):
        shape = [1] * q
        shape[axis] = n
        out.append((torch.arange(n, device=device) // k).view(shape))
    return out


def random_cell_mask(batch: int, grid: tuple[int, ...], k: int, generator: torch.Generator | None = None,
                     device=None) -> torch.Tensor:
    """(B, *grid) bool, True = hidden. Each cell is hidden with probability 1 / 2^q."""
    q = len(grid)
    cells = [(n + k - 1) // k for n in grid]
    hidden = torch.rand(batch, *cells, generator=generator) < 1.0 / 2 ** q
    for axis, n in enumerate(grid):
        hidden = hidden.repeat_interleave(k, dim=axis + 1).narrow(axis + 1, 0, n)
    return hidden.to(device)


def partition_masks(grid: tuple[int, ...], k: int, device=None) -> list[torch.Tensor]:
    """2^q disjoint (*grid) bool masks that cover the grid, from the parity of the cell index."""
    q = len(grid)
    idx = _cell_index(grid, k, device)
    code = sum((i % 2) * 2 ** a for a, i in enumerate(idx))
    code = code.expand(*grid)
    return [code == c for c in range(2 ** q)]


def hide(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set hidden positions of x (B, C, *grid) to zero. mask: (B, *grid) or (*grid)."""
    if mask.dim() == x.dim() - 2:
        mask = mask.unsqueeze(0)
    return x * (~mask).unsqueeze(1).to(x.dtype)


def masked_rec_loss(x_hat: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample mean squared error over the hidden positions (and all channels)."""
    w = mask.unsqueeze(1).to(x.dtype)
    err = ((x_hat - x).pow(2) * w).flatten(1).sum(dim=1)
    count = (w.flatten(1).sum(dim=1) * x.shape[1]).clamp(min=1.0)
    return err / count


@torch.no_grad()
def inpainting_residual(encoder, decoder, x: torch.Tensor, cell_sizes: tuple[int, ...]) -> torch.Tensor:
    """Channel-averaged absolute residual (B, *grid), each position predicted while hidden."""
    grid = tuple(x.shape[2:])
    total = x.new_zeros(x.shape[0], *grid)
    for k in cell_sizes:
        x_hat = torch.zeros_like(x)
        for mask in partition_masks(grid, k, x.device):
            pred = decoder(encoder(hide(x, mask)))
            x_hat = torch.where(mask.unsqueeze(0).unsqueeze(0), pred, x_hat)
        total += (x - x_hat).abs().mean(dim=1)
    return total / len(cell_sizes)
