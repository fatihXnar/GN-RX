"""Pixel-level metrics and the raw-input RX control."""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata


def _flat(scores, labels):
    s = torch.as_tensor(scores).detach().double().flatten().cpu().numpy()
    y = torch.as_tensor(labels).detach().flatten().cpu().numpy().astype(bool)
    keep = np.isfinite(s)
    return s[keep], y[keep]


def auprc(scores, labels) -> float:
    """Average precision (step-wise area under the precision-recall curve). Ties are grouped."""
    s, y = _flat(scores, labels)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    last = np.r_[s[1:] != s[:-1], True]          # end of each block of tied scores
    tp, k = tp[last], np.flatnonzero(last) + 1
    precision = tp / k
    recall_step = np.diff(np.r_[0, tp]) / n_pos
    return float((precision * recall_step).sum())


def auroc(scores, labels) -> float:
    """Mann-Whitney form with average ranks for ties."""
    s, y = _flat(scores, labels)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def per_kind(s: torch.Tensor, Y: torch.Tensor, K: torch.Tensor) -> dict[str, float]:
    """AUPRC of each synthetic anomaly kind against the background pixels (other kinds left out)."""
    from gnrx.data.textures import KINDS
    res = {}
    for code, name in enumerate(KINDS):
        if code == 0 or not bool((K == code).any()):
            continue
        keep = (K == code) | (Y == 0)
        res[name] = auprc(s[keep], (K == code)[keep])
    return res


def _ap_sorted(s: np.ndarray, y: np.ndarray) -> float:
    """auprc of scores already sorted in descending order (stable), with their labels."""
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y)
    last = np.r_[s[1:] != s[:-1], True]
    tp, k = tp[last], np.flatnonzero(last) + 1
    return float((tp / k * (np.diff(np.r_[0, tp]) / n_pos)).sum())


@torch.no_grad()
def auprc_and_kinds(scores, Y, K=None) -> tuple[float, dict[str, float]]:
    """auprc(scores, Y) and per_kind(scores, Y, K) with one sort of all positions instead of one per call: the same
    numbers exactly (a stable sort of all positions, restricted to a subset, is the stable sort of that subset)."""
    s = torch.as_tensor(scores).detach().double().flatten().cpu().numpy()
    y = torch.as_tensor(Y).detach().flatten().cpu().numpy() != 0
    k = None if K is None else torch.as_tensor(K).detach().flatten().cpu().numpy()
    keep = np.isfinite(s)
    s, y = s[keep], y[keep]
    k = None if k is None else k[keep]
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    total = _ap_sorted(s, y)
    kinds = {}
    if k is not None:
        from gnrx.data.textures import KINDS
        k = k[order]
        for code, name in enumerate(KINDS):
            if code == 0 or not bool((k == code).any()):
                continue
            m = (k == code) | ~y
            kinds[name] = _ap_sorted(s[m], (k == code)[m])
    return total, kinds


def _auroc_sorted(s: np.ndarray, y: np.ndarray) -> float:
    """auroc of scores sorted in descending order, with their labels: the Mann-Whitney form with average ranks for
    ties, as auroc (rankdata), from the blocks of tied scores of the sort (no second sort). The rank sum is an
    exact integer or half-integer, so the value agrees with auroc up to the rounding of the last division."""
    n, n_pos = len(s), int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])        # end (inclusive) of each block of ties
    first = np.r_[0, last[:-1] + 1]
    pos = np.diff(np.r_[0, np.cumsum(y, dtype=np.int64)[last]])  # positives per block
    # ascending ranks of the block [first, last] of a descending order: n - last ... n - first; average:
    rank2 = 2 * n - first - last                                # twice the average rank (an integer)
    rsum2 = int((pos * rank2).sum())                            # twice the rank sum of the positives (exact)
    return float((rsum2 / 2 - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pixel_metrics(scores, Y, K=None, device=None, roc: bool = True):
    """auprc_and_kinds and auroc with ONE sort of all positions (2026-11-16, for whole-image tests with ~10^8
    positions, where the CPU sorts took about a minute per model). The same numbers: AP and the per-kind AP read the
    sorted scores only at the ends of the blocks of tied scores, so the order inside a block does not matter and an
    unstable sort gives the identical values; AUROC uses the average ranks of the same blocks (see _auroc_sorted).
    device: where to sort (a CUDA device sorts 10^8 float32 values in well under a second); falls back to the CPU
    when the GPU has no room. Non-finite scores are left out, as in auprc. Returns (AP, {kind: AP}, AUROC or None)."""
    s = torch.as_tensor(scores).detach().flatten()
    if s.dtype not in (torch.float32, torch.float64):    # float32 and float64 keep their values (their ties)
        s = s.double()
    y = torch.as_tensor(Y).detach().flatten().bool()
    k = None if K is None else torch.as_tensor(K).detach().flatten()
    keep = torch.isfinite(s)
    if not bool(keep.all()):
        s, y = s[keep], y[keep]
        k = None if k is None else k[keep]
    order = None
    if device is not None and torch.device(device).type == "cuda":
        try:
            sv, order = torch.sort(s.to(device), descending=True)
            s, order = sv.cpu(), order.cpu()
        except torch.cuda.OutOfMemoryError:
            order = None
            torch.cuda.empty_cache()
    if order is None:
        s, order = torch.sort(s, descending=True)
    s = s.numpy().astype(np.float64)                     # exact for float32 and float64: the ties of auprc
    y = y[order].numpy()
    total = _ap_sorted(s, y)
    kinds = {}
    if k is not None:
        from gnrx.data.textures import KINDS
        k = k[order].numpy()
        for code, name in enumerate(KINDS):
            if code == 0 or not bool((k == code).any()):
                continue
            m = (k == code) | ~y
            kinds[name] = _ap_sorted(s[m], (k == code)[m])
    return total, kinds, (_auroc_sorted(s, y) if roc else None)


def raw_rx(x: torch.Tensor, ridge: float = 1e-6) -> torch.Tensor:
    """Classical in-sample RX on the raw channels of each sample. x: (B, C, *S) -> (B, *S)."""
    B, C = x.shape[:2]
    X = x.flatten(2).transpose(1, 2).double()          # (B, N, C)
    Z = X - X.mean(dim=1, keepdim=True)
    cov = Z.transpose(1, 2) @ Z / Z.shape[1]
    # Relative ridge plus a tiny absolute floor, so a uniform tile (zero covariance) gives s = 0.
    scale = ridge * cov.diagonal(dim1=1, dim2=2).mean(dim=1) + 1e-12
    cov = cov + scale[:, None, None] * torch.eye(C, dtype=cov.dtype, device=cov.device)
    s = (Z * torch.linalg.solve(cov, Z.transpose(1, 2)).transpose(1, 2)).sum(dim=2)
    return s.float().reshape(B, *x.shape[2:])


def score_report(scores: dict[str, torch.Tensor], masks: torch.Tensor) -> dict[str, dict[str, float]]:
    return {name: {"AUPRC": auprc(s, masks), "AUROC": auroc(s, masks)} for name, s in scores.items()}


class BinnedCurve:
    """Streaming AUPRC and AUROC for very many pixels, from score histograms.

    Scores are mapped by `transform` to [0, 1] and counted in `bins` equal bins, separately for
    positives and negatives. Scores in one bin count as ties. With 2^16 bins the error is far below
    the differences reported in the paper. Nonfinite scores are ignored.
    """

    def __init__(self, transform, bins: int = 2 ** 16, device="cpu"):
        self.transform, self.bins = transform, bins
        self.pos = torch.zeros(bins, dtype=torch.float64, device=device)
        self.neg = torch.zeros(bins, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, scores: torch.Tensor, labels: torch.Tensor) -> None:
        s = scores.flatten().double().to(self.pos.device)
        y = labels.flatten().bool().to(self.pos.device)
        keep = torch.isfinite(s)
        s, y = s[keep], y[keep]
        b = (self.transform(s).clamp(0, 1) * (self.bins - 1)).round().long()
        self.pos += torch.bincount(b[y], minlength=self.bins).double()
        self.neg += torch.bincount(b[~y], minlength=self.bins).double()

    def _cumulative(self):
        tp = self.pos.flip(0).cumsum(0)      # thresholds from the highest bin down
        fp = self.neg.flip(0).cumsum(0)
        return tp, fp

    def auprc(self) -> float:
        tp, fp = self._cumulative()
        P = float(tp[-1])
        if P == 0:
            return float("nan")
        new_tp = torch.diff(tp, prepend=tp.new_zeros(1))
        precision = tp / (tp + fp).clamp(min=1)
        return float((precision * new_tp).sum() / P)

    def auroc(self) -> float:
        tp, fp = self._cumulative()
        P, Nn = float(tp[-1]), float(fp[-1])
        if P == 0 or Nn == 0:
            return float("nan")
        tpr = torch.cat([tp.new_zeros(1), tp / P])
        fpr = torch.cat([fp.new_zeros(1), fp / Nn])
        return float(torch.trapezoid(tpr, fpr))


def log_scale(max_value: float):
    """Transform for nonnegative scores up to max_value (u, A, in-sample RX): log1p, scaled to [0, 1]."""
    import math
    top = math.log1p(max_value)
    return lambda s: torch.log1p(s.clamp(min=0)) / top


def unit_scale(s: torch.Tensor) -> torch.Tensor:
    """Transform for probabilities (P, q)."""
    return s
