"""Metrics of whole images and of operating points: image AP, the mean of the k largest scores of an image, the false
positive rate at a detection rate, the best F1."""
from __future__ import annotations

import numpy as np
import torch

from .evaluate import auprc

METRICS = ("pixel AUPRC", "image AP", "FPR@TPR90", "FPR@TPR95", "image F1", "pixel F1")


def average_precision(score: torch.Tensor, label: torch.Tensor) -> float:
    """AP of binary labels ranked by score (ties broken by order; as sklearn's average_precision_score)."""
    order = torch.argsort(score.double(), descending=True)
    y = label.bool()[order].double()
    if y.sum() == 0:
        return float("nan")
    tp = torch.cumsum(y, 0)
    prec = tp / torch.arange(1, len(y) + 1, dtype=torch.float64)
    return float((prec * y).sum() / y.sum())


def topk_score(s, V, k: int = 256):
    z = s.flatten(1).double().masked_fill(~V.flatten(1), float("-inf"))
    return z.topk(min(k, z.shape[1]), 1).values.mean(1)


def fpr_at_tpr(s: torch.Tensor, y: torch.Tensor, tpr: float) -> float:
    pos = torch.sort(s[y], descending=True).values
    if not len(pos) or y.all():
        return float("nan")
    thr = pos[int(np.ceil(tpr * len(pos))) - 1]
    return float((s[~y] >= thr).float().mean())


def f1_max(s: torch.Tensor, y: torch.Tensor) -> float:
    o = torch.argsort(s, descending=True)
    ys = y[o].double()
    tp = torch.cumsum(ys, 0)
    k = torch.arange(1, len(ys) + 1, dtype=torch.float64)
    last = torch.ones(len(ys), dtype=torch.bool)                 # only the last position of tied scores counts
    ss = s[o]
    last[:-1] = ss[1:] != ss[:-1]
    f1 = 2 * tp / (k + ys.sum())
    return float(f1[last].max()) if ys.sum() > 0 else float("nan")


def metrics(sp: torch.Tensor, yp: torch.Tensor, si: torch.Tensor, yi: torch.Tensor) -> dict:
    return {"pixel AUPRC": auprc(sp, yp), "image AP": auprc(si, yi), "FPR@TPR90": fpr_at_tpr(si, yi, 0.90),
            "FPR@TPR95": fpr_at_tpr(si, yi, 0.95), "image F1": f1_max(si, yi), "pixel F1": f1_max(sp, yp),
            "images": int(len(yi)), "defective images": int(yi.sum())}
