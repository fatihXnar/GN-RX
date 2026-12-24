"""The hyperspectral scenes (.mat files with data and map) and random training crops of a scene."""
from __future__ import annotations

from pathlib import Path

import torch


def scenes(root: Path, only):
    files = sorted(root.glob("*/*.mat"))
    order = {"SanDiego": 0, "HYDICE_Urban": 1, "ABU": 2}
    files.sort(key=lambda p: (order.get(p.parent.name, 9), p.name))
    return [f for f in files if not only or f.stem in only]


def crops(X: torch.Tensor, n: int, size: int, gen: torch.Generator) -> torch.Tensor:
    c, H, W = X.shape
    out = []
    for _ in range(n):
        y0 = int(torch.randint(H - size + 1, (), generator=gen)); x0 = int(torch.randint(W - size + 1, (), generator=gen))
        p = X[:, y0:y0 + size, x0:x0 + size]
        p = torch.rot90(p, int(torch.randint(4, (), generator=gen)), (1, 2))
        if bool(torch.randint(2, (), generator=gen)):
            p = p.flip(2)
        out.append(p)
    return torch.stack(out)
