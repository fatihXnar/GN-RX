"""GN-RX (global neural RX): one global RX on the input values joined with learned features, with a robust
background refined by one EM step, a linear head, and a contrast-gated refinement. The model of the paper.

    x --encoder--> f (three levels, 12 channels)        z = [x; f]
    one Gaussian background per image, estimated from the image being scored (no statistics of the training data),
    u = RX distance of z / dimension, and the logit  a log(1 + u) - t + head(f - mu_f), plus the refinement.

The projections of the encoder, the head and the refinement start at zero, so the untrained model is RX on the input
with a robust background. 19,168 parameters for three channels (18,659 without the refinement).

The model and training of the paper
  --final           the final settings: 4 channels per level, 10% trimmed, one EM step, centered head
  --refine headg    the contrast-gated refinement; none: without it (used from 50 pixel-labeled images on)
  --pyramid 4 --dilate   the context switch: the encoder also reads the input at 1/2, 1/4 and 1/8 (shared weights,
                    features summed), dilation 2 in the last level; receptive field about 400 instead of 32 pixels,
                    images of at least 89 pixels per side. --context auto (default) sets it from the size of the labeled
                    anomalies; off without masks
  --rff-map m       the input map of the RX: m <= c (default 0) z = [x; f]; m > c z = [phi(x); f] with m fixed orthogonal
                    random Fourier features. --input-map auto (default) uses m = 2c above 64 channels
  --mixed           mixed supervision (KolektorSDD2, KolektorSDD): image labels for every training image, pixel labels for
                    the split --seg-split N; balanced batches, whole images, an image loss on the mean of the --img-topk
                    largest logits (256 in the paper)
  --sa              no labels: simulated anomalies of DRAEM on defect-free images (needs DTD, --dtd)
  --epochs E        200 (KolektorSDD2, KolektorSDD), 420 (MVTec AD); one epoch of --mixed is every image with a defect and
                    as many without
  --steps 0         the untrained model
Background statistics (--rx): plain (all positions, classical RX), robust (again without the --trim share of largest
distances), em (robust, then the weights times 1 - P of the model's own detection, at least 0.02; the default).
Ablations: --rx robust, --refine none, --model nohead, --pyramid 3, --context off.

Running
  --pack G          G models (seeds) in one pass on the GPU; the results equal those of single training up to rounding
  --save-weights    keeps the models for load_weights and load_ensemble (GN-RX x M: the mean logit map of M seeds)
  GNRX_POOL_CPU=1   keeps the training images in CPU memory (whole KolektorSDD2 images on 8 and 12 GB)
  --crop-rows R     trains on windows of R whole rows (KolektorSDD on 8 GB; its accuracy was not tested)
Models whose results exist are skipped, so a stopped run goes on where it stopped. Results:
<out>/<Material>/results_s<seed>.json, weights in <out>/<Material>/weights/. For KolektorSDD2 the log shows validation
values only. Every result holds numerical checks ("numeric"): non-finite scores, the condition number of every
covariance against its bound D / 0.03 + 1, float32 against float64, constant and saturated images.

Many other options (--help) were tried on validation data and are not part of the model of the paper: other heads and
refinements, windows, pseudo-masks, feature noise, weight averaging, an ImageNet front end (--backbone), a mixture
background. They are off by default. --draft is an earlier version. --model head and gnrx are its reference, the
conditional RX of the package name gnrx.

Example (KolektorSDD2, all masks, five seeds):
  python scripts/train_gnrx.py --final --mixed --refine none --pyramid 4 --dilate --img-topk 256 --epochs 200 --pack 2 \
      --sets ../Data/Suite/real_full --materials KSDD2 --seeds 0 1 2 3 4 --seg-split 246 --out runs/ksdd2/seg246 --save-weights
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import copy
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import train_gnrx_base as TC
import train_packed as TP
from gnrx.data.textures import MATERIALS, load_set
from gnrx.evaluate import auprc, pixel_metrics
from gnrx.losses import PIXEL_EPS, dice_loss, log1mexp, pixel_loss, tv2d
from gnrx.results import write_result

RIDGE = TC.PIXEL_RIDGE          # 0.03
ON_Z = ("gnrx", "nohead")       # models whose RX runs on z = [x; f]
ALIASES = {"grxh": "gnrx", "grx": "nohead"}      # option names before 2026-11-12
W_FLOOR = 0.02                  # smallest background weight of a position in the EM step
FLATTEN = [0.0]                 # --flatten sigma (set by build; 28 Nov 2026): input minus its large-scale shading, 0: off
TRIM_NBHD = [0]                 # --trim-nbhd k (set by build; 27 Nov 2026): trim by the k x k mean distance, 0/1: off
# a training step whose loss or gradient is not finite is skipped (counted in "nonfinite steps"; in a pack that
# model gets a zero gradient for the step, so its Adam state stays finite). Without
# it one such step makes every weight NaN (seen on images of 768 x 768).
# GNRX_SKIP_NONFINITE=0: the earlier behaviour.
SKIP_NONFINITE = [os.environ.get("GNRX_SKIP_NONFINITE", "1") == "1"]
LOG2 = math.log(2.0)
# hard limits of the numerical gate: float32 against float64 (largest logit difference, AUPRC difference) and the
# condition number against its bound D / ridge + 1
# skipped steps: the largest share of skipped (non-finite) training steps that passes. Such steps are rare and do not
# repeat: a dumped step was finite when it was computed again on the same GPU or
# on the CPU, in float32 and float64, and a rerun with the same seeds had none. The step is skipped; more than 0.1% of the steps fails the gate.
GATE = {"f64 logit": 1.0, "f64 AUPRC": 0.002, "cond tolerance": 1.01, "skipped steps": 0.001}


def rff_dim(net) -> int:
    """Channels phi(x) adds to z: m, or r with --rff-rank r (0 without --rff). Before 2026-11-15 the gate left them
    out of the bound D / ridge + 1."""
    return (getattr(net, "rff_rank", 0) or getattr(net, "rff", 0)) if getattr(net, "rff", 0) else 0


# ----------------------------------------------------------------------------------------------- RX with EM
def wstats(Zn: torch.Tensor, w: torch.Tensor, ridge: float = RIDGE, split: int = 0):
    """Weighted mean and regularized covariance per image. Zn (B, N, d), w (B, N) >= 0 -> mu (B, d), C (B, d, d).
    Ridge: ridge times the mean variance of all d dimensions (split = 0), or of the first `split` dimensions (the
    input) and of the others (the features) separately; with split = c and features at zero, the input part is
    then regularized exactly as the in-crop RX of the paper."""
    ws = w.sum(1, keepdim=True).clamp(min=1e-6)
    mu = (w[..., None] * Zn).sum(1) / ws
    D = Zn - mu[:, None]
    C = (w[..., None] * D).transpose(1, 2) @ D / ws[..., None]
    d = Zn.shape[2]
    var = C.diagonal(dim1=1, dim2=2)
    if split:
        lam = torch.cat([(ridge * var[:, :split].mean(1, keepdim=True)).expand(-1, split),
                         (ridge * var[:, split:].mean(1, keepdim=True)).expand(-1, d - split)], 1) + 1e-8
        return mu, C + torch.diag_embed(lam)
    lam = ridge * var.mean(1) + 1e-8
    return mu, C + lam[:, None, None] * torch.eye(d, dtype=Zn.dtype, device=Zn.device)


def maha(Zn: torch.Tensor, mu: torch.Tensor, C: torch.Tensor, st: dict | None = None) -> torch.Tensor:
    """Mahalanobis distance divided by the dimension, per position: (B, N). st (a dict) receives the mean "mu"
    (B, d) and the whitened vectors "W" = L^-1 (z - mu), (B, d, N), of this pass."""
    L = torch.linalg.cholesky(C)
    Wt = torch.linalg.solve_triangular(L, (Zn - mu[:, None]).transpose(1, 2), upper=False)
    if st is not None:
        st["mu"], st["W"] = mu, Wt
    return (Wt * Wt).sum(1) / Zn.shape[2]


BG2_ITERS = 2          # --bg2: EM iterations of the two-component background
BG2_MIX = 0.02         # --bg2: responsibilities kept off 0 and 1 (no component starves)


def two_component(Zn: torch.Tensor, w: torch.Tensor, ridge: float = RIDGE, split: int = 0) -> torch.Tensor:
    """--bg2 (30 Nov, screen 5): the background of an image as a mixture of two Gaussians instead of one, fitted
    with the background weights w (B, N) of the last pass: the two halves of the principal direction of the weighted
    background start the components, then BG2_ITERS EM iterations (responsibilities from the weights, the shares and
    the Gaussian densities). Returns u (B, N): the Mahalanobis distance to the components, divided by d, averaged
    with the final responsibilities, so a position near either component scores low. No parameters."""
    d = Zn.shape[2]
    mu, C = wstats(Zn, w, ridge, split)
    v = torch.linalg.eigh(C.detach())[1][..., -1]                                  # (B, d) principal direction
    r1 = (((Zn - mu[:, None]).detach() @ v[..., None]).squeeze(-1) > 0).to(Zn.dtype)
    R = torch.stack([1.0 - r1, r1]) * (1 - 2 * BG2_MIX) + BG2_MIX                  # (2, B, N)
    for it in range(BG2_ITERS + 1):
        last = it == BG2_ITERS
        with torch.set_grad_enabled(torch.is_grad_enabled() and last):
            dist, ll = [], []
            for k in range(2):
                wk = w * (R[k].detach() if not last else R[k])
                mk, Ck = wstats(Zn, wk, ridge, split)
                dk = maha(Zn, mk, Ck) * d                                          # squared distance
                pk = (wk.sum(1) / w.sum(1).clamp(min=1e-6)).clamp(min=1e-6)
                ll.append(torch.log(pk)[:, None] - 0.5 * (dk + torch.linalg.slogdet(Ck)[1][:, None]))
                dist.append(dk)
        if last:                                         # the responsibilities of these components (no floor)
            Rf = torch.softmax(torch.stack(ll).detach(), 0)
            return (Rf[0] * dist[0] + Rf[1] * dist[1]) / d
        with torch.no_grad():
            R = torch.softmax(torch.stack(ll), 0) * (1 - 2 * BG2_MIX) + BG2_MIX


def rx_image(Zn: torch.Tensor, mode: str, logit_fn=None, trim: float = 0.95, em_steps: int = 1,
             ridge: float = RIDGE, split: int = 0, info: dict | None = None, st: dict | None = None,
             valid: torch.Tensor | None = None, em_all: bool = False, bg2: bool = False):
    """RX of every position of an image against the image's own background. Zn (B, N, d) -> u (B, N).
    mode plain / robust / em (see the module text). logit_fn(u) -> logit, for the weights of the EM step.
    info (a dict): receives the regularized covariance of the last pass under "C" (numerical checks).
    st (a dict): holds the mean and the whitened vectors of the current pass (see maha), for a head that reads them.
    valid (B, N), optional: the real positions of a padded image; the others get weight 0 in every pass (mean,
    covariance, trimming, EM step), so the statistics are those of the real positions alone. Every position is
    still scored."""
    one = (torch.ones(Zn.shape[:2], dtype=Zn.dtype, device=Zn.device) if valid is None
           else valid.to(Zn.dtype))
    n_em = em_steps if mode == "em" else 0
    last = 0 if mode == "plain" else 1 + n_em            # the pass whose score is returned; the earlier passes only
    with torch.set_grad_enabled(torch.is_grad_enabled() and last == 0):   # give weights and need no graph
        mu, C = wstats(Zn, one, ridge, split)
        u = maha(Zn, mu, C, st)
    if mode != "plain":
        if TRIM_NBHD[0] > 1:
            raise ValueError("--trim-nbhd needs the fused path (fast_logit / block_logit), which knows the image grid")
        with torch.no_grad():
            w = ((u <= torch.quantile(u, trim, dim=1, keepdim=True)) if valid is None and not TRIM_FENCE[0] > 0
                 else trim_keep(u, trim, valid)).to(Zn.dtype)
        with torch.set_grad_enabled(torch.is_grad_enabled() and last == 1):
            mu, C = wstats(Zn, w, ridge, split)
            u = maha(Zn, mu, C, st)
        wl = w
        for k in range(n_em):
            with torch.no_grad():
                w2 = ((one if em_all else w) * (1.0 - torch.sigmoid(logit_fn(u)))).clamp(min=W_FLOOR) * one
            with torch.set_grad_enabled(torch.is_grad_enabled() and last == 2 + k):
                mu, C = wstats(Zn, w2, ridge, split)
                u = maha(Zn, mu, C, st)
            wl = w2
        if bg2:                                          # --bg2: the last pass with two background components
            u = two_component(Zn, wl, ridge, split)
    elif bg2:
        raise ValueError("--bg2 needs the robust background (--rx robust or em)")
    if info is not None:
        info["C"] = C.detach()
    return u


GRAM_CHUNK = 1024   # positions per chunk of a Gram matrix on the GPU (see _gram)


def _gram(A: torch.Tensor, Bm: torch.Tensor) -> torch.Tensor:
    """A (B, D, N), Bm (B, E, N) -> A Bm' (B, D, E). On the GPU with many positions the product is taken over chunks
    of GRAM_CHUNK positions and summed: for D, E of about 15 and N in the hundred thousands, cuBLAS picks a kernel
    for the long reduction that is about 50 times slower (768 x 768: 2.2 ms against 0.04 ms). The same sums up to
    rounding; on the CPU (and for few positions) the plain product."""
    B, D, N = A.shape
    K = N // GRAM_CHUNK
    if A.device.type != "cuda" or K < 16:               # few positions (training crops): the plain product is faster
        return A @ Bm.transpose(1, 2)
    E, M = Bm.shape[1], K * GRAM_CHUNK

    def chunks(T, R):
        return T[..., :M].reshape(B, R, K, GRAM_CHUNK).transpose(1, 2).reshape(B * K, R, GRAM_CHUNK)
    G = (chunks(A, D) @ chunks(Bm, E).transpose(1, 2)).view(B, K, D, E).sum(1)
    return G if M == N else G + A[..., M:] @ Bm[..., M:].transpose(1, 2)


def _chol(C: torch.Tensor) -> torch.Tensor:
    """Cholesky factor without the error check (cholesky_ex). The check waits for the GPU, which rules out CUDA graphs
    and costs a synchronization per pass; and with it, a non-finite input raised an error on the CPU while the GPU
    gave non-finite scores. The covariances carry a ridge, so they are positive definite; a failure shows as
    non-finite scores, which the numerical checks count and the training skips (SKIP_NONFINITE)."""
    return torch.linalg.cholesky_ex(C).L


def flatten_lowpass(x: torch.Tensor, sigma: float | None = None, stride: int = 8) -> torch.Tensor:
    """--flatten (against false alarms on large-scale shading): the
    input minus its large-scale shading, x - G_sigma * x per image and channel, so that brightness gradients wider than
    about sigma pixels do not reach the features or the RX. The low-pass is computed on a grid stride times coarser
    (average pooling, a separable Gaussian of sigma / stride with replicated borders, bilinear upsampling): cheap,
    no parameters. x (..., c, H, W); sigma from FLATTEN when None; sigma <= 0: unchanged. A mirrored padding (the
    padded KolektorSDD2 images) is smoothed with the image, as the encoder sees it."""
    sigma = FLATTEN[0] if sigma is None else sigma
    if not sigma or sigma <= 0:
        return x
    shp = x.shape
    H, W = shp[-2:]
    z = x.reshape(-1, 1, H, W)
    small = F.avg_pool2d(z, stride, stride, ceil_mode=True)
    sg = sigma / stride
    r = max(1, int(math.ceil(3 * sg)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-0.5 * (t / sg) ** 2)
    g = g / g.sum()
    b = F.pad(small, (r, r, r, r), mode="replicate")
    b = F.conv2d(F.conv2d(b, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1))
    low = F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
    return (z - low).reshape(shp)


def nbhd_rank(u: torch.Tensor, hw, valid: torch.Tensor | None = None, k: int | None = None) -> torch.Tensor:
    """--trim-nbhd: the distance used to RANK the positions for the trimming, the mean of u over
    the k x k neighborhood of each position (real positions only; k from TRIM_NBHD). The trimmed share is
    unchanged, so a normal image keeps the same number of positions, while a contiguous region of large distances
    (an anomaly and its border) is trimmed before isolated texture peaks. k <= 1: u itself. u (B, N), hw (H, W)."""
    k = TRIM_NBHD[0] if k is None else k
    if k <= 1:
        return u
    if k % 2 == 0:
        raise ValueError(f"--trim-nbhd must be odd, not {k}")
    B, N = u.shape
    H, W = int(hw[0]), int(hw[1])
    U = u.reshape(B, 1, H, W)
    if valid is None:
        r = F.avg_pool2d(U, k, 1, k // 2, count_include_pad=False)
    else:
        V = valid.to(u.dtype).reshape(B, 1, H, W)
        r = F.avg_pool2d(U * V, k, 1, k // 2) / F.avg_pool2d(V, k, 1, k // 2).clamp(min=1e-6)
    return r.reshape(B, N)


TRIM_FENCE = [0.0]                       # --trim-fence k (30 Nov): the trimmed share of each image from its own distances
FENCE_LO, FENCE_HI = 0.005, 0.20         # its bounds


def fence_keep(u: torch.Tensor, k: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    """--trim-fence k: per image, the positions whose
    distance lies above the fence of their log distances, Q3 + k IQR (Tukey's fence on log u), are trimmed, but at
    least FENCE_LO and at most FENCE_HI of the valid positions. On log u the fence is exp(log q3 + k (log q3 - log q1))
    = q3 (q3 / q1)^k with the quartiles q1, q3 of u. u (B, N); valid (B, N) or None. Returns the kept positions."""
    v = torch.ones_like(u, dtype=torch.bool) if valid is None else valid.bool()
    n = v.sum(1).clamp(min=1)
    srt = torch.where(v, u, torch.full_like(u, float("inf"))).sort(1).values
    def q(p):                                            # the order statistic at share p of the valid values
        i = (torch.floor(p * (n - 1).to(u.dtype))).long().clamp(min=0)
        return srt.gather(1, torch.minimum(i, n - 1)[:, None]).squeeze(1)
    q1, q3 = q(0.25).clamp(min=1e-12), q(0.75).clamp(min=1e-12)
    thr = q3 * (q3 / q1) ** k
    thr = torch.minimum(torch.maximum(thr, q(1.0 - FENCE_HI)), q(1.0 - FENCE_LO))
    return (u <= thr[:, None]) & v


def _trim_keep(u: torch.Tensor, trim: float) -> torch.Tensor:
    """u <= torch.quantile(u, trim, dim=1) (linear interpolation), as a bool mask (B, N), without the sort where an
    order statistic is cheaper. The interpolated quantile lies between the order statistics of rank floor(r) and
    floor(r) + 1 (r = trim (N - 1), in float32 as torch.quantile computes it), so u <= q holds exactly for the
    values up to the one of rank floor(r): the k-th smallest value with k = floor(r) + 1. kthvalue is faster on a CPU
    and for many short rows on the GPU; one long row on the GPU is sorted faster."""
    if TRIM_FENCE[0] > 0:                                # --trim-fence: the share per image from its distances
        return fence_keep(u, TRIM_FENCE[0])
    N = u.shape[1]
    if u.device.type == "cuda" and N > 65536:
        return u <= torch.quantile(u, trim, dim=1, keepdim=True)
    k = int(math.floor(float(torch.tensor(trim, dtype=torch.float32) * (N - 1)))) + 1
    return u <= torch.kthvalue(u, min(k, N), dim=1, keepdim=True).values


def trim_keep(u: torch.Tensor, trim: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    """_trim_keep among the valid positions only (valid (B, N) bool or 0/1; None: all): per image, u <= its
    quantile over the n_b valid positions, the k_b-th smallest valid value with k_b = floor(trim (n_b - 1)) + 1,
    as torch.quantile of the valid values alone; invalid positions are never kept. Without valid: _trim_keep."""
    if valid is None:
        return _trim_keep(u, trim)
    if TRIM_FENCE[0] > 0:
        return fence_keep(u, TRIM_FENCE[0], valid)
    v = valid.bool()
    n = v.sum(1).clamp(min=1)                             # (B,)
    k = (torch.floor(torch.tensor(trim, dtype=torch.float32) * (n - 1).float()).long() + 1).clamp(max=n)
    srt = torch.where(v, u, torch.full_like(u, float("inf"))).sort(1).values
    return (u <= srt.gather(1, (k - 1)[:, None])) & v


# True: fast_logit, and block_logit for inference on a CPU; "fused": fast_logit everywhere; False: the reference
# computation (rx_image and the head as written in the module text). The three agree up to rounding (tests).
FAST = [True]
GRAPH_INFER = [os.environ.get("GNRX_CUDA_GRAPH", "1") == "1"]     # GNRXNet.infer: CUDA graphs on the GPU
_POOLS = {}


def _graph_pool(device):
    """One memory pool for all recorded graphs of the process. Without it every graph keeps its own pool (at 768 x 768
    about 1 GB), and a pack of models with graphs for several image sizes fills the GPU. Sharing is safe here: replays
    run one at a time, the input is copied in before and the output copied out right after every replay."""
    if device not in _POOLS:
        _POOLS[device] = torch.cuda.graph_pool_handle()
    return _POOLS[device]


def drop_graphs(net):
    """Free the recorded graphs of a model (after its evaluation)."""
    net.__dict__.pop("_graphs", None)


def fast_logit(x, f, a, t, hw, hb, mode: str = "em", trim: float = 0.95, em_steps: int = 1, ridge: float = RIDGE,
               center: bool = False, info: dict | None = None, valid: torch.Tensor | None = None, em_all: bool = False):
    """The logit of GN-RX (RX of z = [x; f] with the linear or the centered head) in one fused computation: the
    values of rx_image and the head up to rounding, in about a third of the time on a CPU.

    x (B, c, H, W), f (B, df, H, W) -> (B, N). a, t, hb: scalars or (B, 1); hw: None (no head), (df,) or (B, df)
    (one row per image: packed training). The differences to the reference are of form only:
      - z stays in the layout the network gives it, (B, D, N), and is centered once by the mean of the image; a
        pass then needs its weighted mean m of the centered values and C = sum w z z' / sum w - m m' (m is at most
        of the size of one standard deviation, so the subtraction loses nothing; every weighted sum runs over the
        centered values, as in the reference);
      - the Mahalanobis distance is the squared norm of L^-1 (z - m) with the D x D inverse of the Cholesky factor
        (one matrix product instead of a triangular solve with N right-hand sides);
      - the head is one product with the centered features; a pass only shifts it by hw' m.
    As in rx_image, only the last pass carries a gradient. valid (B, N), optional: as in rx_image (the image mean,
    the first pass and the trimming use the real positions only)."""
    c = x.shape[1]
    Z = torch.cat([x, f], 1).flatten(2)                  # (B, D, N)
    D, N = Z.shape[1:]
    vw = None if valid is None else valid.to(Z.dtype)    # (B, N) weights of the real positions
    mean = (Z.mean(2, keepdim=True) if vw is None
            else (Z * vw[:, None]).sum(2, keepdim=True) / vw.sum(1).clamp(min=1.0)[:, None, None])
    Zc = Z - mean
    eye = torch.eye(D, dtype=Z.dtype, device=Z.device)
    if hw is not None:
        hw = hw.reshape(-1, 1, D - c)                    # (1 or B, 1, df)
        h0 = (hw @ Zc[:, c:]).squeeze(1) + hb            # the head of f minus its mean over the image
        if not center:
            h0 = h0 + (hw @ mean[:, c:]).squeeze(1)      # the linear head reads f itself

    def stats(w):                                        # w (B, N) or None (all ones)
        if w is None:
            m, S = None, _gram(Zc, Zc) / N
        else:
            Zw = Zc * w[:, None]
            ws = w.sum(1).clamp(min=1e-6)[:, None, None]
            m = Zw.sum(2, keepdim=True) / ws             # (B, D, 1)
            S = _gram(Zw, Zc) / ws - m @ m.transpose(1, 2)
        lam = ridge * S.diagonal(dim1=1, dim2=2).mean(1) + 1e-8
        C = S + lam[:, None, None] * eye
        Li = torch.linalg.solve_triangular(_chol(C), eye, upper=False)
        W = Li @ Zc if m is None else Li @ Zc - Li @ m
        return (W * W).sum(1) / D, m, C

    def logit(u, m):
        if hw is None:
            return a * torch.log1p(u) - t
        return a * torch.log1p(u) - t + bound(h0 - (hw @ m[:, c:]).squeeze(1) if center and m is not None else h0)

    n_em = em_steps if mode == "em" else 0
    last = 0 if mode == "plain" else 1 + n_em
    grad = torch.is_grad_enabled()
    with torch.set_grad_enabled(grad and last == 0):
        u, m, C = stats(vw)
    if mode != "plain":
        with torch.no_grad():
            w = trim_keep(nbhd_rank(u, x.shape[2:], valid), trim, valid).to(Z.dtype)
        with torch.set_grad_enabled(grad and last == 1):
            u, m, C = stats(w)
        for k in range(n_em):
            with torch.no_grad():
                w2 = ((torch.ones_like(w) if em_all else w) * (1.0 - torch.sigmoid(logit(u, m)))).clamp(min=W_FLOOR)
                if vw is not None:
                    w2 = w2 * vw
            with torch.set_grad_enabled(grad and last == 2 + k):
                u, m, C = stats(w2)
    if info is not None:
        info["C"] = C.detach()
    return logit(u, m)


BLOCK = 1 << 20      # values of z per block of block_logit (4 MB): the temporaries of a sweep stay in the cache


@torch.no_grad()
def block_logit(x, f, a, t, hw, hb, mode: str = "em", trim: float = 0.95, em_steps: int = 1, ridge: float = RIDGE,
                center: bool = False, info: dict | None = None, em_all: bool = False):
    """fast_logit for inference on a CPU: the same sums, taken over blocks of positions, so that every temporary
    stays in the cache (at 768 x 768, z = [x; f] has 35 MB and every full-size operation of fast_logit is bound by
    the memory, not by the arithmetic). The centered z is stored once; the sweeps read it block by block:
    covariance of all positions; first score; statistics of the trimmed set; per EM step, the score, the weights
    and the next statistics in one sweep; the final score and the logit. Arguments and result as in fast_logit
    (no gradient)."""
    B, c = x.shape[:2]
    Zc = torch.cat([x, f], 1).flatten(2)                 # (B, D, N)
    D, N = Zc.shape[1:]
    nb = max(1024, BLOCK // (B * D))
    mean = Zc.mean(2, keepdim=True)
    Zc.sub_(mean)
    eye = torch.eye(D, dtype=x.dtype, device=x.device)
    if hw is not None:
        hw = hw.reshape(-1, 1, D - c)
        hm = (hw @ mean[:, c:]).squeeze(1)               # (1 or B, 1)

    def blocks():
        for i in range(0, N, nb):
            yield i, Zc[:, :, i:i + nb]

    def factor(S, sm=None, ws=None):                     # sums -> mean m (B, D, 1) or None, L^-1, L^-1 m
        if sm is None:
            m, S = None, S / N
        else:
            ws = ws.clamp(min=1e-6)[:, None, None]
            m = sm[:, :, None] / ws
            S = S / ws - m @ m.transpose(1, 2)
        lam = ridge * S.diagonal(dim1=1, dim2=2).mean(1) + 1e-8
        C = S + lam[:, None, None] * eye
        Li = torch.linalg.solve_triangular(_chol(C), eye, upper=False)
        return m, Li, (None if m is None else Li @ m), C

    def score(zb, Li, b):
        W = Li @ zb
        if b is not None:
            W.sub_(b)
        return W.mul_(W).sum(1).div_(D)

    def logit(u, zb, m):
        if hw is None:
            return a * torch.log1p(u) - t
        h = (hw @ zb[:, c:]).squeeze(1) + hb
        if not center:
            h = h + hm
        elif m is not None:
            h = h - (hw @ m[:, c:]).squeeze(1)
        return a * torch.log1p(u) - t + bound(h)

    S = torch.zeros(B, D, D, dtype=x.dtype, device=x.device)
    for i, zb in blocks():
        S += zb @ zb.transpose(1, 2)
    m, Li, b, C = factor(S)
    out = torch.empty(B, N, dtype=x.dtype, device=x.device)
    if mode != "plain":
        u1 = out                                         # the first score lives in the output buffer
        for i, zb in blocks():
            u1[:, i:i + nb] = score(zb, Li, b)
        keep = _trim_keep(nbhd_rank(u1, x.shape[2:]), trim)   # (B, N) bool: the trimmed set
        S.zero_(); sm = torch.zeros(B, D, dtype=x.dtype, device=x.device); ws = torch.zeros(B, dtype=x.dtype, device=x.device)
        for i, zb in blocks():
            w = keep[:, i:i + nb].to(x.dtype)
            zw = zb * w[:, None]
            S += zw @ zb.transpose(1, 2); sm += zw.sum(2); ws += w.sum(1)
        m, Li, b, C = factor(S, sm, ws)
        for k in range(em_steps if mode == "em" else 0):
            S2, sm2, ws2 = torch.zeros_like(S), torch.zeros_like(sm), torch.zeros_like(ws)
            for i, zb in blocks():
                w = keep[:, i:i + nb].to(x.dtype)
                if em_all:                               # --em-all: every position, weighted by 1 - P
                    w = torch.ones_like(w)
                w = (w * (1.0 - torch.sigmoid(logit(score(zb, Li, b), zb, m)))).clamp_(min=W_FLOOR)
                zw = zb * w[:, None]
                S2 += zw @ zb.transpose(1, 2); sm2 += zw.sum(2); ws2 += w.sum(1)
            m, Li, b, C = factor(S2, sm2, ws2)
    for i, zb in blocks():
        out[:, i:i + nb] = logit(score(zb, Li, b), zb, m)
    if info is not None:
        info["C"] = C
    return out


def _starts(n: int, w: int) -> list[int]:
    """Window corners along one axis: 0, w, 2w, ...; the last window ends at the border (it overlaps its neighbour
    when n is not a multiple of w)."""
    s = list(range(0, n - w + 1, w))
    return s if s[-1] + w == n else s + [n - w]


def window_logit(fn, x, f, w: int, *args):
    """--rx-window: the features of the whole image (the encoder sees all of it), but the RX background and the
    centered head per window of w x w positions (each window its own image, as the crops in training). Windows tile
    the image; where the last row or column of windows overlaps the one before, the later window scores the overlap.
    x (B, c, H, W), f (B, df, H, W) -> logits (B, H W)."""
    B, c, H, W = x.shape
    ys, xs = _starts(H, min(w, H)), _starts(W, min(w, W))
    wh, ww = min(w, H), min(w, W)
    xt = torch.cat([x[:, :, y:y + wh, x0:x0 + ww] for y in ys for x0 in xs])           # (T B, c, wh, ww)
    ft = torch.cat([f[:, :, y:y + wh, x0:x0 + ww] for y in ys for x0 in xs])
    lt = fn(xt, ft, *args).view(len(ys) * len(xs), B, wh, ww)
    out = x.new_empty(B, H, W)
    k = 0
    for y in ys:
        for x0 in xs:
            out[:, y:y + wh, x0:x0 + ww] = lt[k]
            k += 1
    return out.view(B, H * W)


def crop_batch(x: torch.Tensor, oy: torch.Tensor, ox: torch.Tensor, S: int, S2: int | None = None) -> torch.Tensor:
    """x (B, C, H, W) or (B, H, W) -> the windows x[b, :, oy[b]:oy[b]+S, ox[b]:ox[b]+S2] (one gather per axis);
    S2 None: square windows (S2 = S)."""
    two = x.dim() == 3
    if two:
        x = x[:, None]
    B, C, H, W = x.shape
    S2 = S if S2 is None else S2
    ar = torch.arange(S, device=x.device)
    r = (oy.to(x.device)[:, None] + ar)[:, None, :, None].expand(B, C, S, W)
    x = x.gather(2, r)
    if S2 == W:                                          # whole rows (--crop-rows): no column gather
        return x[:, 0] if two else x
    ac = torch.arange(S2, device=x.device)
    col = (ox.to(x.device)[:, None] + ac)[:, None, None, :].expand(B, C, S, S2)
    x = x.gather(3, col)
    return x[:, 0] if two else x


def crop_offsets(steps: int, batch: int, H: int, W: int, S: int, seed: int, S2: int | None = None) -> torch.Tensor:
    """(steps, batch, 2) window corners for --crop (S x S) or --crop-rows (S x S2, S2 = W), from a generator of
    their own (seed + 313)."""
    S2 = S if S2 is None else S2
    if S > H or S2 > W:
        raise ValueError(f"crop {S} x {S2} is larger than the training images ({H} x {W})")
    g = torch.Generator().manual_seed(seed + 313)
    return torch.stack([torch.randint(H - S + 1, (steps, batch), generator=g),
                        torch.randint(W - S2 + 1, (steps, batch), generator=g)], -1)


def img_topk(a) -> int:
    """Positions in the image score (--img-topk; 0: 16 with --mixed, else 1 = the largest score)."""
    k = getattr(a, "img_topk", 0) or 0
    return k if k > 0 else (16 if getattr(a, "mixed", False) else 1)


def area_share(P: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """The flagged area of each map: the mean probability over its real positions. P (B, H, W), valid (B, H, W) bool
    or None (all real) -> (B,)."""
    if valid is None:
        return P.flatten(1).mean(1)
    v = valid.to(P.dtype)
    return (P * v).flatten(1).sum(1) / v.flatten(1).sum(1).clamp(min=1.0)


def tv2d_real(P: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """gnrx.losses.tv2d over the pairs of neighbouring real positions only (padded images): the mean absolute
    difference of vertical and of horizontal neighbours, averaged over the two directions. valid None: tv2d."""
    if valid is None:
        return tv2d(P)
    v = valid.bool()
    pv, ph = v[:, 1:] & v[:, :-1], v[:, :, 1:] & v[:, :, :-1]
    dv = ((P[:, 1:] - P[:, :-1]).abs() * pv).flatten(1).sum(1) / pv.flatten(1).sum(1).clamp(min=1)
    dh = ((P[:, :, 1:] - P[:, :, :-1]).abs() * ph).flatten(1).sum(1) / ph.flatten(1).sum(1).clamp(min=1)
    return 0.5 * (dv + dh)


def largest_share(Y: torch.Tensor, valid: torch.Tensor | None = None, S: int = 0) -> float:
    """The largest anomaly share among label maps Y (n, H, W) as the model sees them: of each whole image (S = 0),
    or of the S x S training window with the most anomaly pixels (S > 0: every window, by an integral image), over
    the real pixels when valid (n, H, W) is given. 0 for no maps or maps without anomalies."""
    best = 0.0
    for i in range(len(Y)):
        y = (Y[i] > 0).double()
        v = torch.ones_like(y) if valid is None else valid[i].double()
        y = y * v
        if not S or S >= min(y.shape):
            best = max(best, float(y.sum() / v.sum().clamp(min=1.0)))
            continue
        def win(m):                                      # sums over every S x S window
            I = F.pad(m.cumsum(0).cumsum(1), (1, 0, 1, 0))
            return I[S:, S:] - I[:-S, S:] - I[S:, :-S] + I[:-S, :-S]
        best = max(best, float((win(y) / win(v).clamp(min=1.0)).max()))
    return best


def area_rho(a, Y=None, labeled=None, valid=None, masks=None) -> float:
    """The threshold rho of the area hinge. --rho-rule fixed: --rho. --rho-rule data (2026-11-16): the largest
    anomaly share among the pixel-labelled training inputs as the model sees them (whole images or the training
    windows of --crop, real pixels only), or among the simulated anomaly masks (--sa), plus --rho-margin. Images
    without anomalies have share 0, so a set whose only pixel labels are clean images gets the margin. Training
    data only."""
    if getattr(a, "rho_rule", "fixed") == "fixed":
        return a.rho
    if masks is not None:
        top = largest_share(masks)
    else:
        idx = labeled.nonzero()[:, 0]
        top = largest_share(Y[idx], None if valid is None else valid[idx], getattr(a, "crop", 0) or 0)
    return min(1.0, top + a.rho_margin)


def image_score(logit: torch.Tensor, valid: torch.Tensor | None = None, k: int = 1) -> torch.Tensor:
    """Image score: the mean of the k largest logits of each image's real positions. logit (B, H, W) or (B, N),
    valid the same shape (bool) or None -> (B,)."""
    z = logit.flatten(1)
    if valid is not None:
        z = z.masked_fill(~valid.reshape(z.shape).bool(), float("-inf"))
    return z.topk(min(k, z.shape[1]), dim=1).values.mean(1)


def mixed_rows(Y: torch.Tensor, labeled: torch.Tensor, steps: int, batch: int, gen: torch.Generator):
    """Batches of mixed supervision (--mixed): every image has its image label (defect or not), the labeled ones
    (and every image without a defect) also their pixel labels. Each batch holds batch // 2 images with a defect and
    the rest without (balanced sampling, with replacement). Returns rows (steps, batch), pixel_ok (n,) bool (the
    pixel loss applies), y_image (n,) bool."""
    yimg = Y.flatten(1).bool().any(1).cpu()
    pos, neg = yimg.nonzero()[:, 0], (~yimg).nonzero()[:, 0]
    if len(pos) == 0 or len(neg) == 0:
        raise SystemExit("--mixed needs training images with and without defects")
    npos = batch // 2
    rows = torch.stack([torch.cat([pos[torch.randint(len(pos), (npos,), generator=gen)],
                                   neg[torch.randint(len(neg), (batch - npos,), generator=gen)]]) for _ in range(steps)])
    return rows, labeled.cpu().bool() | ~yimg, yimg


def defect_offsets(off: torch.Tensor, rows: torch.Tensor, nl: int, Y: torch.Tensor, S: int, p: float,
                   seed: int, ok: torch.Tensor | None = None) -> torch.Tensor:
    """--crop-defect p: for the labeled crops of a batch (the first nl) whose image has a defect, with probability p
    the window row is redrawn so that the window holds the defect rows (as much of them as fit), uniformly among such
    windows; the column is kept. off (steps, batch, 2) from crop_offsets, rows (steps, batch) image indices, Y the
    masks of the images (n, H, W). Its own generator (seed + 919): without p (0) the offsets are unchanged. ok (n,)
    bool: only these images' masks may place a window (--mixed: the pixel-labelled ones; the masks of images with
    an image label only are never read)."""
    if p <= 0 or S <= 0:
        return off
    H = Y.shape[1]
    any_r = Y.flatten(2).amax(2) > 0 if Y.dim() == 3 else None   # (n, H): rows with defect pixels
    has = any_r.any(1)
    if ok is not None:
        has = has & ok.to(has.device)
    r0 = torch.where(has, any_r.float().argmax(1), torch.zeros_like(has, dtype=torch.long))
    r1 = torch.where(has, H - 1 - any_r.flip(1).float().argmax(1), torch.zeros_like(has, dtype=torch.long))
    lo = (r1 - S + 1).clamp(min=0)                        # windows [o, o + S) holding [r0, r1], or a part of it
    hi = r0.clamp(max=H - S)
    lo, hi = torch.minimum(lo, hi), torch.maximum(lo, hi)
    g = torch.Generator().manual_seed(seed + 919)
    off = off.clone()
    idx = rows[:, :nl]
    pick = has[idx] & (torch.rand(idx.shape, generator=g) < p)
    u = torch.rand(idx.shape, generator=g)
    new = lo[idx] + (u * (hi[idx] - lo[idx] + 1).float()).long().clamp(max=(hi[idx] - lo[idx]))
    off[:, :nl, 0] = torch.where(pick, new, off[:, :nl, 0])
    return off


# ----------------------------------------------------------------------------------------------- model
class MixAct(torch.nn.Module):
    """GELU on the first half of the channels, sine on the second half (--act mix)."""

    def forward(self, x):
        h = x.shape[-3] // 2
        return torch.cat([F.gelu(x[..., :h, :, :]), torch.sin(x[..., h:, :, :])], -3)


def blur(s: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of maps s (B, 1, H, W) with gradient: kernel of 4 sigma + 1 taps, reflected borders, separable."""
    r = max(1, int(round(2 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=s.dtype, device=s.device).pow(2) / (2 * sigma ** 2))
    k = k / k.sum()
    s = F.conv2d(F.pad(s, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(s, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


REFINE_SIGMAS = (1.0, 2.0)
REFINE_HIDDEN = [4]              # --refine-hidden: hidden channels of the refinement head (set by build)
LEARN_BLUR = [0.0]               # --learn-blur: upper bound of the learned blur width in pixels, 0: off (set by build)
LEARN_BLUR_START = 0.5           # its start (pixels): near the identity, and where the gradient in sigma is not 0


def learned_blur(s: torch.Tensor, sigma: torch.Tensor, radius: int) -> torch.Tensor:
    """Gaussian blur of maps s (B, 1, H, W) with a learnable width sigma (a scalar tensor, > 0): separable kernel of
    fixed radius (2 x the upper bound), reflected borders, differentiable in sigma. As sigma goes to 0 the kernel
    becomes the identity (no smoothing)."""
    x = torch.arange(-radius, radius + 1, device=s.device, dtype=s.dtype)
    k = torch.exp(-x.pow(2) / (2 * sigma.to(s.dtype).pow(2)))
    k = k / k.sum()
    H, W = s.shape[-2:]
    rh, rw = min(radius, H - 1), min(radius, W - 1)    # reflect padding needs the pad below the side
    kh = k[radius - rh: radius + rh + 1] / k[radius - rh: radius + rh + 1].sum()
    kw = k[radius - rw: radius + rw + 1] / k[radius - rw: radius + rw + 1].sum()
    s = F.conv2d(F.pad(s, (rw, rw, 0, 0), mode="reflect"), kw.view(1, 1, 1, -1))
    return F.conv2d(F.pad(s, (0, 0, rh, rh), mode="reflect"), kh.view(1, 1, -1, 1))
HEAD_BOUND = [0.0]               # --head-bound kappa (set by build): the head term and the refinement residual
                                 # become kappa tanh(./kappa); 0: unbounded (the frozen model)


BACKBONES = {"effb0": "efficientnet_b0"}   # --backbone (side study, 21 Nov): frozen ImageNet front ends, RGB only
_BB_CACHE: dict = {}


def bb_frozen_params(name: str, stage: int) -> int:
    """Parameters of the frozen front end (counted apart from the trained ones in every table)."""
    return sum(p.numel() for p in _bb_net(name, stage, "cpu", torch.float32).parameters())


def _bb_net(name: str, stage: int, device, dtype):
    """The truncated, frozen, ImageNet-pretrained network (stages 0..stage of torchvision's features), cached per
    device and dtype, in eval mode (frozen batch norm). Not a submodule of the model: never trained or packed."""
    key = (name, stage, str(device), dtype)
    if key not in _BB_CACHE:
        import torchvision
        fn = getattr(torchvision.models, BACKBONES[name])
        net = fn(weights="IMAGENET1K_V1").features[:stage + 1].eval().to(device=device, dtype=dtype)
        for p in net.parameters():
            p.requires_grad_(False)
        _BB_CACHE[key] = net
    return _BB_CACHE[key]


@torch.no_grad()
def bb_features(x: torch.Tensor, name: str, stage: int, k: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    """--backbone: frozen pretrained features at full resolution. x (B, 3, H, W) -> (B, k, H, W).
    Each image is standardized per channel over its real positions (the network sees the contrast of the image, as
    after the ImageNet normalization, whatever the scaling of the data set); the outputs of the last two stages
    (EfficientNet-B0: 24 channels at 1/4, 40 at 1/8) are upsampled bilinearly to the input size, joined, and
    mapped to k channels by a fixed orthonormal projection (seed 0, the same for every model), each output channel
    standardized over the image. No gradient: the encoder of GN-RX is the only trained feature source."""
    B, c, H, W = x.shape
    if c != 3:
        raise ValueError("--backbone: RGB inputs only (3 channels)")
    if valid is None:
        mu, sd = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True)
    else:
        w = valid.view(B, 1, H, W).to(x.dtype)
        n = w.sum((2, 3), keepdim=True).clamp(min=1.0)
        mu = (x * w).sum((2, 3), keepdim=True) / n
        sd = (((x - mu) ** 2 * w).sum((2, 3), keepdim=True) / n).sqrt()
    h = (x - mu) / sd.clamp(min=1e-6)
    net = _bb_net(name, stage, x.device, x.dtype)
    outs = []
    for i, layer in enumerate(net):
        h = layer(h)
        if i >= stage - 1:
            outs.append(F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False))
    g = torch.cat(outs, 1)                               # (B, C, H, W)
    C = g.shape[1]
    if ("Q", C) not in _BB_CACHE:
        _BB_CACHE[("Q", C)] = torch.linalg.qr(torch.randn(C, C, generator=torch.Generator().manual_seed(0),
                                                          dtype=torch.float64))[0]
    Pm = _BB_CACHE[("Q", C)][:k].to(device=x.device, dtype=x.dtype)   # (k, C) orthonormal rows
    g = torch.einsum("kc,bchw->bkhw", Pm, g)
    return (g - g.mean((2, 3), keepdim=True)) / g.std((2, 3), keepdim=True).clamp(min=1e-6)


def bound(h):
    """--head-bound (the logits reached +-643 with head and refinement): the learned corrections to the RX score are bounded,
    kappa tanh(h / kappa), so they can sharpen or suppress the RX score by at most kappa (in logits) but never replace
    it. No parameters; tanh is the identity near 0, so the untrained model (head and residual zero) is unchanged."""
    k = HEAD_BOUND[0]
    if k <= 0 or not torch.is_tensor(h):
        return h
    return k * torch.tanh(h / k)
REFINE_TAU = 1e-3               # --refine headg: contrast gate v / (v + tau^2), v the input variance of the image


def contrast_gate(x: torch.Tensor, valid: torch.Tensor | None = None, tau: float = REFINE_TAU) -> torch.Tensor:
    """v / (v + tau^2) per image, v the variance of the input over its (real) positions, mean over the channels.
    x (B, c, H, W), valid (B, N) bool or None -> (B,). 0 for a constant image; about 1 for any image with contrast
    above about 30 tau (standardized inputs: tau = 1e-3)."""
    X = x.flatten(2)
    if valid is None:
        v = X.var(2, unbiased=False).mean(1)
    else:
        w = valid.to(X.dtype)[:, None]
        n = w.sum(2).clamp(min=1.0)
        mu = (X * w).sum(2) / n
        v = (((X - mu[..., None]) ** 2) * w).sum(2).div(n).mean(1)
    return v / (v + tau ** 2)


class Refine(torch.nn.Module):
    """--refine: a learned spatial refinement of the logit map s after the global RX (local context after the
    global one). Each kind starts as the identity (its last weights are zero), so the untrained model stays the
    robust RX on the input, and it is a residual on s:
      blur  s + alpha_1 (G_1 s - s) + alpha_2 (G_2 s - s), G_sigma a Gaussian blur (sigma 1 and 2 px): a learned
            mix of no blur and two blurs, 2 parameters (alpha < 0 sharpens);
      conv  s + conv3x3(GELU(conv3x3(sigmoid(s)))), 1 -> 8 -> 1 channels: a free 3 x 3 pattern on the probability
            map, 153 parameters;
      head  s + conv3x3(GELU(conv3x3([sigmoid(s); f]))), 1 + df -> 4 -> 1 channels: the probability map and the
            features (the head's inputs) with spatial context, 509 parameters at df = 12.
      head0 the safe head (2026-11-15): as head, but its inputs are centred by their mean over the image and both
            convolutions have no bias, so a constant image (any constant p and f) gets the residual 0 exactly (GELU(0)
            = 0, reflected borders keep a constant map constant): the refinement adds only local contrast to the
            map and cannot flag a flat image (head flagged constant crops in 2 of 51 models). 504
            parameters at df = 12. With a valid-pixel channel (padded images) the means run over the real pixels.
      headg the gated head (2026-11-16): as head (biases, uncentred inputs: it keeps what the absolute level
            of p and f says), with its residual multiplied by the contrast gate of the input image, v / (v + tau^2)
            (contrast_gate, tau = 1e-3): a constant or nearly constant image gets no residual, so it cannot be
            flagged by the refinement (the failure of head), while every image with contrast gets the full head.
            509 parameters at df = 12.
    Input z (B, 1 [+ df] [+ 1] [+ 1], H, W): the logit map first, then the features for 'head', 'head0' and 'headg',
    then (valid = True) the real positions (1) of a padded image, then for 'headg' the gate (constant per image)."""

    KINDS = ("none", "blur", "conv", "head", "head0", "headg")

    def __init__(self, kind: str, df: int, valid: bool = False, hidden: int = 4):
        super().__init__()
        if kind not in self.KINDS[1:]:
            raise ValueError("--refine: " + ", ".join(self.KINDS))
        self.kind, self.valid = kind, bool(valid)
        self.needs_f = kind in ("head", "head0", "headg")
        self.needs_gate = kind == "headg"
        self.blur_max = float(LEARN_BLUR[0])            # --learn-blur (25 Nov): sigma = blur_max x sigmoid(blur_u)
        if self.blur_max > 0:                            # in (0, blur_max); starts at LEARN_BLUR_START pixels
            q = LEARN_BLUR_START / self.blur_max
            self.blur_u = torch.nn.Parameter(torch.tensor(math.log(q / (1 - q))))
        if kind == "blur":
            self.alpha = torch.nn.Parameter(torch.zeros(len(REFINE_SIGMAS)))
            return
        cin, hid = (1, 8) if kind == "conv" else (1 + df, hidden)
        bias = kind != "head0"
        self.c1 = torch.nn.Conv2d(cin, hid, 3, padding=1, padding_mode="reflect", bias=bias)
        self.c2 = torch.nn.Conv2d(hid, 1, 3, padding=1, padding_mode="reflect", bias=bias)
        with torch.no_grad():
            self.c2.weight.zero_()
            if bias:
                self.c2.bias.zero_()

    def forward(self, z):
        gt = None
        if self.needs_gate:                              # the last channel: the contrast gate of the image
            gt, z = z[:, -1:, :1, :1], z[:, :-1]
        if self.valid:                                   # the last channel: the real positions
            v, z = z[:, -1:], z[:, :-1]
        s = z[:, :1]
        if self.kind == "blur":
            return s + sum(a_ * (blur(s, sg) - s) for a_, sg in zip(self.alpha, REFINE_SIGMAS))
        h = torch.sigmoid(s) if self.kind == "conv" else torch.cat([torch.sigmoid(s), z[:, 1:]], 1)
        if self.kind == "head0":                         # centred inputs: a constant image gives exactly 0
            if self.valid:                               # the mean over the real pixels of a padded image
                h = h - (h * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True).clamp(min=1.0)
            else:
                h = h - h.mean((2, 3), keepdim=True)
        r = bound(self.c2(F.gelu(self.c1(h))))         # --head-bound: at most kappa
        out = s + (r * gt if gt is not None else r)
        return self.smooth(out)

    def sigma(self) -> torch.Tensor:
        """--learn-blur: the learned blur width in pixels."""
        return self.blur_max * torch.sigmoid(self.blur_u)

    def smooth(self, out):
        """--learn-blur: the learned Gaussian blur of the final logit map (identity when off)."""
        if self.blur_max <= 0:
            return out
        return learned_blur(out, self.sigma(), int(math.ceil(2 * self.blur_max)))


class ImageHead(torch.nn.Module):
    """--img-head (2026-11-16; after the decision part of Bozic et al.): a learned image score from the
    pooled score map and features of an image, added to the top-k mean of the logits:
        image logit = mean of the k largest logits + w' q + b,   q = [max s, top-16 mean s, mean s, max f, mean f]
    over the real positions (3 + 2 df inputs, 28 parameters at df = 12). w and b start at zero, so the image score
    starts as the top-k mean."""

    def __init__(self, df: int):
        super().__init__()
        self.lin = torch.nn.Linear(3 + 2 * df, 1)
        with torch.no_grad():
            self.lin.weight.zero_(); self.lin.bias.zero_()

    def forward(self, q):
        return self.lin(q).squeeze(-1)


def image_stats(s: torch.Tensor, f: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """The inputs q of ImageHead: s (B, N) logits, f (B, df, N) features, valid (B, N) bool or None -> (B, 3 + 2 df)."""
    if valid is None:
        valid = torch.ones_like(s, dtype=torch.bool)
    vb = valid.bool()
    n = vb.sum(1, keepdim=True).clamp(min=1).to(s.dtype)
    sm = s.masked_fill(~vb, float("-inf"))
    k = min(16, s.shape[1])
    s0 = s.masked_fill(~vb, 0.0)
    fv = f.masked_fill(~vb[:, None], float("-inf"))
    f0 = f.masked_fill(~vb[:, None], 0.0)
    return torch.cat([sm.amax(1, keepdim=True), sm.topk(k, 1).values.mean(1, keepdim=True), s0.sum(1, keepdim=True) / n,
                      fv.amax(2), f0.sum(2) / n], 1)


class GNRXNet(torch.nn.Module):
    """The CN-RX network (TC.GNRXBase: encoder, projections, scalars a0 and t, and for model 'head' its linear head)
    with the score of this study. Built like the labeled CN-RX of the paper, so the same seed gives the same
    initial encoder."""

    def __init__(self, c: int, model: str = "gnrx", rx: str = "em", width: int = 8, d: int = 8, levels: int = 3,
                 trim: float = 0.95, em_steps: int = 1, ridge_mode: str = "joint", ridge: float = RIDGE,
                 head_mode: str = "linear", head_std: float = 0.0, head_seed: int = 0, act: str = "gelu",
                 sin_per_level: int = 0, gate: float = 0.0, window: int = 0, rff: int = 0, rff_scale: float = 1.0, block: str = "plain",
                 rff_kind: str = "rff", rff_rank: int = 0, refine: str = "none", valid_channel: bool = False,
                 em_all: bool = False, pyramid: int = 1, dilate: bool = False, img_head: bool = False,
                 backbone: str = "", bb_dim: int = 16, bb_stage: int = 3):
        super().__init__()
        model = ALIASES.get(model, model)
        self.split = c if ridge_mode == "block" else 0
        self.m = TC.GNRXBase(c, levels, term="cond", use_ux=True, res_head=(model != "nohead"), width=width, d=d,
                         dilate=dilate)
        self.bb, self.bb_dim, self.bb_stage = (backbone if backbone not in ("", "none") else ""), int(bb_dim), int(bb_stage)
        if self.bb:                                     # --backbone: k frozen pretrained channels join the features
            if self.bb not in BACKBONES or c != 3 or model not in ("gnrx", "nohead") or sin_per_level:
                raise ValueError("--backbone effb0: RGB inputs, the models gnrx / nohead, no --sin-per-level")
            self.m.df = self.m.df + self.bb_dim         # the head, the refinement and the image head read them too
            if model != "nohead":
                self.m.head = torch.nn.Conv2d(self.m.df, 1, 1)
                torch.nn.init.zeros_(self.m.head.weight); torch.nn.init.zeros_(self.m.head.bias)
        self.em_all = bool(em_all)                      # --em-all: the EM step weights every position by 1 - P
        self.bg2 = False                                # --bg2 (set by build): two background components
        self.m.pyramid = int(pyramid)                   # --pyramid S: features of S scales, shared weights, summed
        self.img_head = bool(img_head)
        if self.img_head:                               # --img-head: a learned image score (ImageHead)
            if model != "gnrx":
                raise ValueError("--img-head: for the model gnrx")
            self.m.imghead = ImageHead(self.m.df)
        self.model, self.rx, self.trim, self.em_steps, self.c = model, rx, trim, em_steps, c
        self.block = block
        if block == "ds":                               # depthwise-separable 3 x 3 convolutions in the encoder: a
            for blk in self.m.blocks:                   # depthwise 3 x 3 (one filter per channel) and a pointwise
                for i, layer in enumerate(blk):         # 1 x 1, about 9 / c_out of the weights (cheap width)
                    if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
                        ci, co = layer.in_channels, layer.out_channels
                        blk[i] = torch.nn.Sequential(
                            torch.nn.Conv2d(ci, ci, 3, padding=layer.padding, dilation=layer.dilation, groups=ci,
                                            padding_mode=layer.padding_mode, bias=False),
                            torch.nn.Conv2d(ci, co, 1))
        elif block != "plain":
            raise ValueError("--block: plain or ds")
        self.on_z = model in ON_Z                       # RX of z = [x; f] (gnrx, nohead) or of the input (head, base)
        self.refine = refine if refine != "none" else ""
        # valid_channel: the input carries one more channel after the c image channels, 1 at the real pixels of a
        # padded image (mirrored padding to a common size, e.g. KolektorSDD2). The encoder sees the c channels
        # (the mirrored border gives it context); the RX statistics use the real positions only (valid in
        # fast_logit / rx_image); every position is scored, and the metrics read the real positions.
        self.valid_channel = bool(valid_channel)
        if self.valid_channel and not (model == "gnrx" or model == "nohead"):
            raise ValueError("a valid-pixel channel: for the models gnrx and nohead")
        if self.refine:                                 # inside m, so packed training stacks it with the encoder
            if model != "gnrx":
                raise ValueError("--refine: for the model gnrx")
            self.m.refine = Refine(refine, self.m.df, self.valid_channel, REFINE_HIDDEN[0])
        self.ridge = ridge if self.on_z else self.m.pixel_ridge
        if head_mode in ("center", "white", "addc") and model != "gnrx":
            raise ValueError("the head modes center, white and addc belong to the model gnrx")
        self.head_mode = head_mode                      # linear; add: softplus(head) - log 2; center; white; addc
        self.info = None                                # a dict here receives the covariance of the last pass
        self.act, self.sin_per_level, self.gate = act, sin_per_level, gate
        self.window = window                            # > 0: RX statistics per window of an image larger than this
        self.rff, self.rff_scale = rff, rff_scale       # > 0: m fixed random Fourier features of the input join the RX
        self.rff_kind, self.rff_rank = rff_kind, rff_rank   # z = [x; phi(x); f] (no parameters; drawn per seed)
        if rff:
            if model not in ON_Z:
                raise ValueError("--rff: for the models gnrx and nohead")
            if rff_kind not in ("rff", "orf") or not 0 <= rff_rank < rff:
                raise ValueError("--rff-kind rff | orf, and 0 <= --rff-rank < --rff")
            g = torch.Generator().manual_seed(head_seed + 7919)
            if rff_kind == "orf":                       # orthogonal random features (Yu et al., 2016): blocks of c
                blocks = []                             # orthonormal directions, each row with a chi(c) length,
                for _ in range(math.ceil(rff / c)):     # so the kernel is still Gaussian
                    Q, _ = torch.linalg.qr(torch.randn(c, c, generator=g, dtype=torch.float64))
                    blocks.append(torch.randn(c, c, generator=g, dtype=torch.float64).norm(dim=1)[:, None] * Q.T)
                W = torch.cat(blocks)[:rff].float()
            else:
                W = torch.randn(rff, c, generator=g)
            self.register_buffer("rff_W", W)
            self.register_buffer("rff_b", torch.rand(rff, generator=g) * (2 * math.pi))
        if act != "gelu":                               # no parameters: the start of the encoder is unchanged
            make = {"mix": MixAct, "relu": torch.nn.ReLU, "silu": torch.nn.SiLU}[act]
            for blk in self.m.blocks:
                for i, layer in enumerate(blk):
                    if isinstance(layer, torch.nn.GELU):
                        blk[i] = make()
        if sin_per_level:
            if not 0 < sin_per_level <= d or not self.on_z:
                raise ValueError("--sin-per-level: between 1 and --d, for the models gnrx and nohead")
            self.register_buffer("sin_mask", (torch.arange(d * levels) % d >= d - sin_per_level).view(-1, 1, 1))
        if self.on_z:                                   # untrained: f = 0, the score is RX on the input
            with torch.no_grad():
                for p in self.m.proj:
                    p.weight.zero_(); p.bias.zero_()
                if head_std > 0 and model == "gnrx":    # f = 0, so the head is still zero on every input
                    g = torch.Generator().manual_seed(head_seed + 991)
                    self.m.head.weight.copy_(torch.randn(self.m.head.weight.shape, generator=g) * head_std)

    def n_parameters(self) -> int:
        """Parameters used at inference: encoder, projections, a and t, and the head (not for model 'nohead')."""
        n = sum(p.numel() for p in self.m.blocks.parameters()) + sum(p.numel() for p in self.m.proj.parameters()) + 2
        n += sum(p.numel() for p in self.m.refine.parameters()) if self.refine else 0
        n += sum(p.numel() for p in self.m.imghead.parameters()) if self.img_head else 0
        return n + (sum(p.numel() for p in self.m.head.parameters()) if self.model != "nohead" else 0)

    def __getstate__(self):                             # copies and pickles leave the recorded graphs behind
        d = self.__dict__.copy()
        d.pop("_graphs", None)
        return d

    @torch.no_grad()
    def infer(self, x):
        """forward for inference. On the GPU the whole forward pass of one input shape is recorded once as a CUDA graph
        and replayed (GNRX_CUDA_GRAPH=0: off): GN-RX launches about 150 small kernels per call, so the GPU otherwise
        waits for the Python side (about 3 ms per call at any image size). The same values (the same kernels).
        Falls back to the plain call where a graph cannot be recorded (reference computation, numerical checks, and
        the low-rank phi: its eigendecomposition waits for the GPU, which a recording does not allow; 2026-11-15, on
        KolektorSDD2 the failed recording left the CUDA stream unusable)."""
        if (x.device.type != "cuda" or self.training or self.info is not None or not GRAPH_INFER[0]
                or not (self.on_z and FAST[0]) or (self.rff and getattr(self, "rff_rank", 0))
                or getattr(self, "bg2", False)):              # --bg2: the eigendecomposition also waits for the GPU
            return self(x)
        graphs = self.__dict__.setdefault("_graphs", {})
        key = (tuple(x.shape), x.dtype, x.device, self.m.a0.data_ptr(),    # moved weights: a new recording
               self.window, self.rx, self.trim, self.em_steps)                  # and the options read in forward
        g = graphs.get(key)
        if g is None:
            if len(graphs) >= 8:
                graphs.clear()
            sx = x.clone()
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):               # warm-up: kernel choices and memory before recording
                    for _ in range(2):
                        self(sx)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=_graph_pool(x.device)):
                    sy = self(sx)
                g = (graph, sx, sy)
            except RuntimeError:
                g = False                                # not recordable: plain calls for this shape
            graphs[key] = g
        if g is False:
            return self(x)
        graph, sx, sy = g
        sx.copy_(x)
        graph.replay()
        return sy.clone()

    def rx_input(self, x, valid=None):
        """The input part of z: x, or [x; phi(x)] with --rff m. phi(x) = sqrt(2) cos(W x / sigma + b), W ~ N(0, I)
        and b ~ U(0, 2 pi) fixed, sigma = rff_scale x the RMS distance between two positions of the image
        (sqrt(2 x the summed channel variances): per image, like the RX statistics). The phases then spread by about
        a radian, so a feature varies less than an input channel (variance about 0.3 for three channels); with
        --rff-rank r the r components are scaled to unit variance. phi carries no gradient."""
        if not self.rff:
            return x
        with torch.no_grad():
            if valid is None:
                var = x.flatten(2).var(2)
            else:                                       # the variance of the real positions
                vw = valid.to(x.dtype)[:, None]
                n_ = vw.sum(2).clamp(min=2.0)
                mu_ = (x.flatten(2) * vw).sum(2) / n_
                var = (((x.flatten(2) - mu_[..., None]) ** 2) * vw).sum(2) / (n_ - 1)
            sig = self.rff_scale * (2 * var.sum(1)).clamp(min=1e-12).sqrt()        # (B,)
            proj = torch.einsum("mc,bchw->bmhw", self.rff_W.to(x.device, x.dtype), x) / sig.view(-1, 1, 1, 1)
            phi = math.sqrt(2.0) * torch.cos(proj + self.rff_b.to(x.device, x.dtype).view(1, -1, 1, 1))
            if self.rff_rank:                           # low rank (as in low-rank RX): phi centered over the image
                B, m, H, W = phi.shape                  # and projected on the r leading eigenvectors of its own
                P = phi.flatten(2)                      # covariance, scaled to unit variance
                if valid is None:
                    P = P - P.mean(2, keepdim=True)
                    C = P @ P.transpose(1, 2) / P.shape[2]
                else:                                   # the statistics of the real positions
                    vw = valid.to(P.dtype)[:, None]
                    n_ = vw.sum(2, keepdim=True).clamp(min=1.0)
                    P = P - (P * vw).sum(2, keepdim=True) / n_
                    C = (P * vw) @ P.transpose(1, 2) / n_
                ev, U = torch.linalg.eigh(C.double())
                U, ev = U[..., -self.rff_rank:].to(x.dtype), ev[..., -self.rff_rank:].to(x.dtype)
                phi = ((U.transpose(1, 2) @ P) / ev.clamp(min=1e-12).sqrt()[..., None]).view(B, self.rff_rank, H, W)
        if getattr(self, "rff_only", False):            # --rff-only: z = [phi(x); f], x leaves the RX
            return phi
        return torch.cat([x, phi], 1)

    def feats(self, x):
        """The features that enter the RX and the head: the projections, some of them through a sine."""
        f = self.m.features(x)
        if self.bb:                                     # --backbone: the frozen channels after the learned ones
            f = torch.cat([f, bb_features(x, self.bb, self.bb_stage, self.bb_dim).to(f.dtype)], 1)
        if self.sin_per_level:
            f = torch.where(self.sin_mask, torch.sin(f), f)
        if self.gate:                                   # no contrast, no features: the score is RX on the input
            v = x.flatten(2).var(2).mean(1).view(-1, 1, 1, 1)
            f = f * (v / (v + self.gate ** 2))
        return f

    def split_valid(self, x):
        """x (B, c [+ 1], H, W) -> the image channels and the valid positions (B, N) bool, or None."""
        if not self.valid_channel:
            return x, None
        return x[:, :-1], (x[:, -1] > 0.5).flatten(1)

    def forward(self, x):
        """x (B, c [+ 1 valid], H, W) -> logit (B, N): the score of the global RX, then the refinement (--refine)."""
        x, valid = self.split_valid(x)
        x = flatten_lowpass(x)                          # --flatten (off: unchanged)
        f = self.feats(x)
        s = self.score(x, f, valid)
        return self.refine_logit(s, f, valid, x) if self.refine else s

    @torch.no_grad()
    def image_logit(self, x, k: int = 16):
        """--img-head: the image score of each image, x (B, c [+ 1], H, W) -> (B,): the mean of the k largest logits
        of its real positions plus ImageHead of the pooled logits and features (one more forward pass)."""
        x, valid = self.split_valid(x)
        x = flatten_lowpass(x)
        f = self.feats(x)
        s = self.score(x, f, valid)
        s = self.refine_logit(s, f, valid, x) if self.refine else s
        q = image_stats(s, f.flatten(2).to(s.dtype), valid)
        return image_score(s, valid, k) + self.m.imghead(q)

    def refine_logit(self, s, f, valid=None, x=None):
        """--refine on logits s (B, N) of maps with the size of f (B, df, H, W); valid (B, N): the real positions;
        x (B, c, H, W): the input, for the contrast gate of --refine headg."""
        B, _, H, W = f.shape
        z = s.view(B, 1, H, W)
        if self.m.refine.needs_f:
            z = torch.cat([z, f.to(z.dtype)], 1)
        if self.m.refine.valid:
            z = torch.cat([z, valid.view(B, 1, H, W).to(z.dtype)], 1)
        if self.m.refine.needs_gate:
            g = contrast_gate(x, valid).to(z.dtype).view(B, 1, 1, 1).expand(B, 1, H, W)
            z = torch.cat([z, g], 1)
        return self.m.refine(z).reshape(B, H * W)

    def score(self, x, f, valid=None):
        """The logit of the global RX and the head, before --refine. valid (B, N): the real positions (or None)."""
        m = self.m
        x = self.rx_input(x, valid)                            # [x; phi(x)] with --rff; the encoder saw x alone
        c = x.shape[1]
        a = torch.exp(m.a0)
        if self.on_z and FAST[0] and self.head_mode in ("linear", "center") and not self.split and not self.bg2:
            head = self.model != "nohead"
            block = (FAST[0] is True and not torch.is_grad_enabled() and x.device.type == "cpu"
                     and valid is None)                 # block_logit has no valid positions: fast_logit then
            fn = block_logit if block else fast_logit
            args = (a, m.t, m.head.weight.view(-1) if head else None, m.head.bias if head else 0.0,
                    self.rx, self.trim, self.em_steps, self.ridge, self.head_mode == "center", self.info)
            if self.window and (x.shape[2] > self.window or x.shape[3] > self.window):
                if valid is not None or self.em_all:
                    raise ValueError("--rx-window with a valid-pixel channel or --em-all is not supported")
                return window_logit(fn, x, f, self.window, *args)
            kw = {"em_all": True} if self.em_all else {}
            return fn(x, f, *args, **kw) if valid is None else fn(x, f, *args, valid=valid, **kw)
        h = m.head(f).flatten(1) if self.model != "nohead" else 0.0
        if self.head_mode == "add" and self.model != "nohead":
            h = F.softplus(h) - LOG2                    # zero at the start; the head can only add to the RX score
        h = bound(h)                                    # --head-bound (no-op for 0.0 and unbounded models)
        fn = lambda u: a * torch.log1p(u) - m.t + h     # the logit, also for the weights of the EM step
        if self.on_z:                                   # gnrx, nohead: the RX of z = [x; f]
            Zn = torch.cat([x, f], 1).flatten(2).transpose(1, 2)
            if self.head_mode in ("center", "white", "addc"):   # the head reads the features relative to the
                st, hw, hb = {}, m.head.weight.view(-1), m.head.bias       # background of the image:
                if self.head_mode == "center":          # f - mu_f of the current pass,
                    fn = lambda u: a * torch.log1p(u) - m.t + bound((Zn[..., c:] - st["mu"][:, None, c:]) @ hw + hb)
                elif self.head_mode == "addc":          # the same, and the head can only add,
                    fn = lambda u: (a * torch.log1p(u) - m.t
                                    + bound(F.softplus((Zn[..., c:] - st["mu"][:, None, c:]) @ hw + hb) - LOG2))
                else:                                   # or the feature rows of the whitened vectors L^-1 (z - mu)
                    fn = lambda u: a * torch.log1p(u) - m.t + bound(st["W"][:, c:].transpose(1, 2) @ hw + hb)
                return fn(rx_image(Zn, self.rx, fn, self.trim, self.em_steps, self.ridge, self.split, self.info, st,
                                   valid, em_all=self.em_all, bg2=self.bg2))
            return fn(rx_image(Zn, self.rx, fn, self.trim, self.em_steps, self.ridge, self.split, self.info,
                               valid=valid, em_all=self.em_all, bg2=self.bg2))
        if self.rx == "plain":                          # head: in-crop RX on the input + linear head, b = 0;
            return fn(TC.in_crop_rx(x, m.pixel_ridge))  # plain: the computation of the paper (gnrx/fastmath.py)
        return fn(rx_image(x.flatten(2).transpose(1, 2), self.rx, fn, self.trim, self.em_steps, m.pixel_ridge, 0,
                           self.info))


def aug_k(step: int, x: torch.Tensor) -> int:
    """The flip / rotation of a training step (train_packed.AUGK). For non-square inputs the 90-degree rotations
    become the shape-keeping ones (180-degree rotation, flips), so every step keeps the batch shape."""
    k = int(TP.AUGK[step])
    if x.shape[-1] != x.shape[-2]:
        k = (k & 4) | ((k & 1) << 1)                     # rotations by 0 or 180 degrees, with or without a flip
    return k


def seen_ok(K: torch.Tensor, kinds) -> torch.Tensor:
    """Crops whose anomalous positions all belong to the given kinds (crops without anomalies included)."""
    bad = torch.ones(max(int(K.max()) + 2, 8), dtype=torch.bool)
    bad[0] = False
    for k in kinds:
        bad[k] = False
    return ~bad[K.long()].flatten(1).any(1)


def labeled_subset(n: int, frac: float, seed: int, K=None, kinds=()):
    """The labeled crops: the rule of every training script (seed + 23); with kinds, only crops of these kinds."""
    labeled = torch.zeros(n, dtype=torch.bool)
    if frac > 0:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))
        if kinds:
            perm = perm[seen_ok(K, kinds)[perm]]
        labeled[perm[:round(frac * n)]] = True
    return labeled


def build(c: int, a, seed: int = 0) -> "GNRXNet":
    """The model of the options a (the random numbers of the encoder come from the current torch seed). c: the
    channels of the input tensors (with a valid-pixel channel, one more than the image channels)."""
    vc = bool(getattr(a, "valid_channel", False))
    REFINE_HIDDEN[0] = int(getattr(a, "refine_hidden", 4))
    LEARN_BLUR[0] = float(getattr(a, "learn_blur", 0.0) or 0.0)
    if LEARN_BLUR[0] > 0 and getattr(a, "refine", "none") in ("none", "blur"):
        raise SystemExit("--learn-blur acts after the refinement: give --refine conv, head, head0 or headg")
    HEAD_BOUND[0] = float(getattr(a, "head_bound", 0.0) or 0.0)
    TRIM_NBHD[0] = int(getattr(a, "trim_nbhd", 0) or 0)
    TRIM_FENCE[0] = float(getattr(a, "trim_fence", 0.0) or 0.0)
    FLATTEN[0] = float(getattr(a, "flatten", 0.0) or 0.0)
    m_map = int(getattr(a, "rff_map", 0) or 0)
    mode = getattr(a, "input_map", "rx")
    if not m_map and not getattr(a, "rff", 0) and not getattr(a, "rff_only", False) and (
            mode == "krx" or (mode == "auto" and c - vc > KRX_CHANNELS)):
        m_map = 2 * (c - vc)                             # --input-map krx / auto: m = 2c
    if m_map:                                            # --rff-map m: the input map of the RX
        if getattr(a, "rff", 0) or getattr(a, "rff_only", False):
            raise SystemExit("--rff-map replaces --rff / --rff-only: give one of them")
        if m_map > c - vc:                               # m > c: z = [orf(x); f] with m orthogonal random features
            a = copy.copy(a)
            a.rff, a.rff_kind, a.rff_only = m_map, "orf", True
    if getattr(a, "rff_only", False) and not getattr(a, "rff", 0):
        raise SystemExit("--rff-only needs --rff m")
    net = GNRXNet(c - vc, a.model, a.rx, a.width, a.d, getattr(a, "levels", 3), a.trim, a.em_steps, a.ridge_mode,
                   getattr(a, "ridge", RIDGE), getattr(a, "head_mode", "linear"), getattr(a, "head_std", 0.0), seed,
                   getattr(a, "act", "gelu"), getattr(a, "sin_per_level", 0), getattr(a, "gate", 0.0),
                   getattr(a, "rx_window", 0), getattr(a, "rff", 0), getattr(a, "rff_scale", 1.0),
                   getattr(a, "block", "plain"), getattr(a, "rff_kind", "rff"), getattr(a, "rff_rank", 0),
                   getattr(a, "refine", "none"), getattr(a, "valid_channel", False), getattr(a, "em_all", False),
                   getattr(a, "pyramid", 1), getattr(a, "dilate", False), getattr(a, "img_head", False),
                   getattr(a, "backbone", "") or "", getattr(a, "bb_dim", 16), getattr(a, "bb_stage", 3))
    net.rff_only = bool(getattr(a, "rff_only", False))
    net.bg2 = bool(getattr(a, "bg2", False))
    return net


def init_from(net, path: str) -> dict:
    """--init: copy the parameters of a stored model into net (same options). Buffers (the running reference
    statistics mu, C, ready) are not copied: they start anew on the new data. A first-layer weight whose input
    channels differ is mapped when the stored model has 3 image channels and net 1 (RGB -> gray): the sum over
    R, G, B gives the same response to a gray image as the RGB model gives to it repeated in three channels; and
    when the stored model has 1 channel and net 3 (gray -> RGB, 26 Nov): the weight divided by 3 in each of R, G, B
    gives an RGB image the response of the gray model to the mean of its channels.
    Returns {"init": path, "mapped": [names]}."""
    b = torch.load(path, weights_only=False, map_location="cpu")
    if b.get("kind") != "gnrx":
        raise SystemExit(f"--init {path}: not a GN-RX model of --save-weights")
    src = b["state"]
    own = dict(net.named_parameters())
    mapped = []
    with torch.no_grad():
        for k, p in own.items():
            if k not in src:
                raise SystemExit(f"--init {path}: parameter {k} missing (other model options?)")
            w = src[k]
            if w.shape != p.shape:
                same = w.dim() == 4 and p.dim() == 4 and w.shape[0] == p.shape[0] and w.shape[2:] == p.shape[2:]
                if same and w.shape[1] == 3 and p.shape[1] == 1:
                    w = w.sum(1, keepdim=True)
                    mapped.append(k)
                elif same and w.shape[1] == 1 and p.shape[1] == 3:
                    w = w.repeat(1, 3, 1, 1) / 3.0
                    mapped.append(k)
                else:
                    raise SystemExit(f"--init {path}: {k} has shape {tuple(w.shape)}, the model {tuple(p.shape)}")
            p.copy_(w.to(p.dtype))
    return {"init": str(path), "mapped": mapped}


def maybe_init(net, a, seed: int):
    """--init with {seed} replaced; records the source on the model (net.init_info, written to the result)."""
    if getattr(a, "init", ""):
        net.init_info = init_from(net, a.init.format(seed=seed))
    return net


# ----------------------------------------------------------------------------------------------- training
def new_options(a) -> bool:
    """Any training option set (packed training only)."""
    return (getattr(a, "ema", 0) > 0 or getattr(a, "lr_sched", "const") != "const" or getattr(a, "feat_noise", 0) > 0
            or getattr(a, "mask_dilate", 0) > 1 or getattr(a, "dist_weight", 0) > 0 or getattr(a, "img_head", False)
            or getattr(a, "mixed_sa", 0) > 0 or getattr(a, "swa", 0) > 0 or getattr(a, "sa_img", 0) > 0
            or getattr(a, "sa_krx", 0) > 0 or getattr(a, "sa_self", 0) > 0)


def lr_factor(a, step: int) -> float:
    """The learning-rate factor of step (--lr-sched)."""
    if getattr(a, "lr_sched", "const") != "cosine":
        return 1.0
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, a.steps)))


def edge_targets(Y: torch.Tensor, dilate: int = 0, p: float = 0.0, valid: torch.Tensor | None = None,
                 max_val: float = 1.0) -> torch.Tensor:
    """Training targets after Bozic et al. (2021, their code: Dataset.distance_transform): the pixel labels dilated
    with a square of side dilate (> 1), and with p > 0 a weight for each anomalous pixel, max_val (d / d_max)^p, d its
    Euclidean distance to the nearest normal pixel and d_max the largest d of its connected region (8-connectivity);
    normal pixels keep weight 1 (their KolektorSDD2 runs: dilate 15, p 2, max_val 3). Returned as one float map
    (n, H, W): 0 for normal pixels, the weight (> 0) for anomalous ones (1 without p), so the targets go through the
    pool, crops and flips of training like plain labels. valid: real pixels (padded images)."""
    y = (Y > 0).float()
    if dilate > 1:
        if dilate % 2 == 0:
            raise SystemExit("--mask-dilate: an odd side")
        y = F.max_pool2d(y[:, None], dilate, stride=1, padding=dilate // 2)[:, 0]
    if valid is not None:
        y = y * valid.float()
    if p <= 0:
        return y
    from scipy import ndimage
    out = y.clone()
    for i in torch.nonzero(y.flatten(1).amax(1) > 0)[:, 0].tolist():
        m = y[i].numpy() > 0
        lab, k = ndimage.label(m, structure=[[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        d = ndimage.distance_transform_edt(m)
        w = d.copy()
        for j in range(1, k + 1):
            r = lab == j
            w[r] = max_val * (d[r] / d[r].max()) ** p
        out[i] = torch.from_numpy(w).float() * y[i]
    return out


def feature_mask_bank(H: int, W: int, n: int = 256, seed: int = 2000) -> torch.Tensor:
    """n DRAEM masks (n, H, W) bool for --feat-noise, drawn at the next multiple of 32 and cropped (the Perlin noise
    of DRAEM needs sides divisible by its largest scale)."""
    from gnrx.data.draem import draem_mask
    g = torch.Generator().manual_seed(seed)
    H2, W2 = -(-H // 32) * 32, -(-W // 32) * 32
    return torch.stack([draem_mask(H2, W2, g)[:H, :W] for _ in range(n)])


def train(X, Y, frac, seed, a, device, K=None, bank=None, stats=None, ignore=None):
    """One model. X (n, c, H, W) standardized, Y (n, H, W). bank, stats: simulated anomalies (--sa; X holds the
    clean crops then). ignore (n, H, W) bool: positions that are not taken as normal in the pixel loss (outside
    the simulated anomalies), for transductive training on images that may hold real anomalies (scripts/
    hsi_gnrx_train.py). Returns the trained GNRXNet (eval) and the reconstruction loss every 500 steps."""
    if new_options(a) or getattr(a, "label_sa", 0) > 0:
        raise SystemExit("--ema, --swa, --lr-sched, --feat-noise, --mask-dilate, --dist-weight, --img-head, --label-sa, --sa-img, "
                         "--sa-krx, --sa-self: "
                         "with --pack only")
    n, c, H, W = X.shape
    S = getattr(a, "crop", 0)
    OFF = crop_offsets(a.steps, a.batch, H, W, S, seed) if S else None
    if S:                                                # the windows are what the model sees in training
        H = W = S
    batch = a.batch
    torch.manual_seed(seed)                              # as train_packed.setup_base: seed, labeled subset, model
    labeled = labeled_subset(n, frac, seed, K, a.seen_kinds)
    if getattr(a, "labeled_mask", None) is not None:    # a fixed labeled set of the data (KolektorSDD2 splits)
        labeled = a.labeled_mask.clone()
    L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
    vc = bool(getattr(a, "valid_channel", False))       # the last channel of X: the real pixels (padded images)
    ci = c - vc                                          # image channels
    a.model = ALIASES.get(a.model, a.model)
    if getattr(a, "distill", ""):
        raise SystemExit("--distill needs packed training (--pack >= 1)")
    net = maybe_init(build(c, a, seed), a, seed)
    lam_r = a.lam_r if a.model in ON_Z else 0.0
    lam_det = 0.0 if getattr(a, "recon_only", False) else 1.0
    dec = None
    if lam_r > 0:                                        # the per-pixel decoder of the paper (training only)
        dec = torch.nn.Sequential(torch.nn.Conv2d(net.m.df - getattr(net, "bb_dim", 0) * bool(getattr(net, "bb", "")), 32, 1), torch.nn.ReLU(), torch.nn.Conv2d(32, ci, 1))
        dec = dec.to(device)
    net = net.to(device)
    gen = torch.Generator().manual_seed(seed)
    mgen = torch.Generator().manual_seed(seed + 77)      # masked patches
    synthetic = bank is not None
    nl = batch // 2 if synthetic else TP.nl_of(len(L_idx), len(U_idx), batch)
    if synthetic:                                        # the "labeled" half is drawn from all (clean) crops
        L_idx = U_idx
    mixed = bool(getattr(a, "mixed", False))
    if mixed:                                            # image labels for all, pixel labels for some; balanced
        rows, PIX, YI = mixed_rows(Y, labeled, a.steps, batch, gen)
        nl, rows = batch, list(rows)
        PIX, YI = PIX.to(device), YI.to(device).float()
    if nl == 0:
        raise SystemExit("this script needs labels (--fraction > 0) or simulated anomalies (--sa)")
    rows = rows if mixed else []
    for _ in range(0 if mixed else a.steps):             # the batch sequence of train_packed
        parts = [L_idx[torch.randint(len(L_idx), (nl,), generator=gen)]]
        if batch - nl:
            parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
        rows.append(torch.cat(parts))
    if S and getattr(a, "crop_defect", 0) > 0 and not synthetic:
        OFF = defect_offsets(OFF, torch.stack(rows), nl, Y, S, a.crop_defect, seed)
    rho = area_rho(a, Y, labeled, X[:, -1] > 0.5 if vc else None, bank[0] if synthetic else None)
    n_act = torch.zeros(2, dtype=torch.long)               # area hinge active: all steps, the last fifth of them
    n_all = torch.zeros(2, dtype=torch.long)
    if synthetic:
        Mb, Tb, Bb = (t.to(device) for t in bank)
        SIDX = torch.randint(len(Mb), (a.steps, nl), generator=torch.Generator().manual_seed(1000 + seed))
        st_m, st_s = stats[0][:ci].to(device).view(1, ci, 1, 1), stats[1][:ci].to(device).view(1, ci, 1, 1)
    m = net.m
    scal = [m.a0, m.b, m.t]
    params = [p for p in net.parameters() if p.requires_grad] + (list(dec.parameters()) if dec is not None else [])
    groups = [{"params": [p for p in params if all(p is not q for q in scal)], "lr": a.lr},
              {"params": scal, "lr": 1e-2}]
    if getattr(a, "head_lr", 0) > 0 and a.model == "gnrx":           # the head with its own learning rate
        hp = list(m.head.parameters())
        groups[0]["params"] = [p for p in groups[0]["params"] if all(p is not q for q in hp)]
        groups.append({"params": hp, "lr": a.head_lr})
    opt = torch.optim.Adam(groups, fused=torch.device(device).type == "cuda")   # the same steps up to rounding, faster
    X, Y = X.to(device), Y.to(device).float()
    IG = ignore.to(device) if ignore is not None else None
    hist, bad = [], 0
    a_hi = math.log(a.a_max) if getattr(a, "a_max", 0) > 0 else None
    net.train()
    for step in range(a.steps):
        idx = rows[step].to(device)
        x, y = X[idx], Y[idx]
        ig = IG[idx].float() if IG is not None else None
        if S:
            x, y = crop_batch(x, OFF[step, :, 0], OFF[step, :, 1], S), crop_batch(y, OFF[step, :, 0], OFF[step, :, 1], S)
            if ig is not None:
                ig = crop_batch(ig, OFF[step, :, 0], OFF[step, :, 1], S)
        if not a.no_augment:                             # one flip / rotation per step for crops and masks
            k = aug_k(step, x)
            x, y = TP.dihedral(x, k), TP.dihedral(y, k)
            if ig is not None:
                ig = TP.dihedral(ig, k)
        v = x[:, -1] > 0.5 if vc else None               # (B, H, W) real pixels
        if vc:
            x = x[:, :-1]
        x0 = x
        if synthetic:                                    # DRAEM blend in the standardized space of the material
            si = SIDX[step].to(device)
            mk_ = Mb[si].to(x.dtype)[:, None]
            if vc:                                       # anomalies only on real pixels
                mk_ = mk_ * v[:nl, None].to(x.dtype)
            tex = (Tb[si].to(x.dtype) / 255.0 - st_m) / st_s
            beta = Bb[si].to(x.dtype).view(nl, 1, 1, 1)
            x = torch.cat([x[:nl] * (1 - mk_) + mk_ * ((1 - beta) * tex + beta * x[:nl]), x[nl:]])
            y = torch.cat([mk_[:, 0], y[nl:] * 0])
        xin = torch.cat([x, v[:, None].to(x.dtype)], 1) if vc else x       # what the network reads
        if a.model == "base":                            # the computation of train_gnrx_base.train, for the parity test
            is_lab = (torch.arange(batch, device=device) < nl)[:, None, None]
            if step == 0:
                with torch.no_grad():
                    m.update_reference(m.phi(x), torch.where(is_lab, 1.0 - y, torch.ones_like(y)).flatten(1)
                                       .clamp(min=0.02))
            logit = m(x)[0]
            with torch.no_grad():
                m.update_reference(m.last_phi, torch.where(is_lab, 1.0 - y, 1.0 - torch.sigmoid(logit)).flatten(1)
                                   .clamp(min=0.02))
            logit = logit[:nl]
        else:
            logit = net(xin[:nl]).view(nl, H, W)         # the other crops of the batch carry no label loss
        log_P = F.logsigmoid(logit)
        P = log_P.exp()
        lp = log_P
        if ig is not None or vc or mixed:                # ignored positions: P fixed near 0, no gradient, so they
            skip = torch.zeros_like(log_P, dtype=torch.bool)       # add nothing to the BCE and the Dice terms
            if ig is not None:
                skip |= (ig[:nl] > 0.5) & (y[:nl] < 0.5)
            if vc:                                       # padded positions carry no label
                skip |= ~v[:nl]
            if mixed:                                    # defective images without pixel labels: no pixel loss
                skip |= ~PIX[idx][:, None, None]
            lp = torch.where(skip, torch.full_like(log_P, -30.0), log_P)
        vr = v[:nl] if vc else None                      # total variation and area over the real pixels only
        ar = area_share(P, vr)
        on = PIX[idx].to(ar.dtype) if mixed else torch.ones_like(ar)     # the area prior where pixel labels apply
        per = pixel_loss(lp, y[:nl]) + a.lam_tv * tv2d_real(P, vr) + a.lam_area * F.relu(ar - rho) * on
        with torch.no_grad():
            act, cnt = int(((ar > rho).to(on.dtype) * on).sum()), int(on.sum())
            n_act[0] += act; n_all[0] += cnt
            if step >= a.steps - a.steps // 5:
                n_act[1] += act; n_all[1] += cnt
        if mixed:                                        # the image loss on the top-k mean of the logits
            per = per + a.lam_img * F.binary_cross_entropy_with_logits(
                image_score(logit, v[:nl] if vc else None, img_topk(a)), YI[idx], reduction="none")
        loss = per.mean()
        if lam_det != 1.0:                               # --recon-only: the detection loss has weight 0
            loss = loss * lam_det
        if lam_r > 0:                                    # masked reconstruction of the original crops, all 8
            gh, gw = H // a.patch, W // a.patch
            hid = (torch.rand(batch, 1, gh, gw, generator=mgen) < a.ratio).float().to(device)
            hid = F.interpolate(hid, size=(H, W), mode="nearest")
            xr = dec(m.features(x * (1.0 - hid)))
            if vc:                                       # the loss on real hidden pixels only
                hid = hid * v[:, None].to(hid.dtype)
            l_r = (((xr - x0) ** 2) * hid).sum() / (hid.sum() * ci).clamp(min=1.0)
            loss = loss + lam_r * l_r
            if step % 500 == 0:
                hist.append(round(float(l_r.detach()), 4))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        nonfinite = not bool(torch.isfinite(gn)) or not bool(torch.isfinite(loss.detach()))
        bad += int(nonfinite)
        if not nonfinite or not SKIP_NONFINITE[0]:      # a step with a non-finite loss or gradient is skipped:
            opt.step()                                   # one such step would make every weight NaN
        with torch.no_grad():
            m.a0.clamp_(min=-3.0, max=a_hi); m.b.clamp_(min=0.0, max=0.0)        # b = 0 (unused)
    net.nonfinite_steps = bad                            # steps with a non-finite loss or gradient norm
    net.area_rho = rho
    net.area_hinge_share = (n_act.double() / n_all.clamp(min=1).double()).tolist()
    return net.eval(), hist


class _StepProfiler:
    """GNRX_PROFILE=1: profiles training steps 50 to 59 and prints the operator table (no effect on the results)."""

    def __init__(self, device):
        from torch.profiler import ProfilerActivity, profile
        self.cuda = torch.device(device).type == "cuda"
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.cuda else [])
        self.prof, self.t = profile(activities=acts), 0.0

    def step(self, k):
        if k == 50:
            self.sync(); self.prof.__enter__(); self.t = time.perf_counter()
        elif k == 60:
            self.sync(); self.prof.__exit__(None, None, None)
            print(f"profile: {1000 * (time.perf_counter() - self.t) / 10:.1f} ms per step", flush=True)
            key = "self_device_time_total" if self.cuda else "self_cpu_time_total"
            print(self.prof.key_averages().table(sort_by=key, row_limit=25, max_name_column_width=50), flush=True)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def _step_profiler(steps, device):
    return _StepProfiler(device) if os.environ.get("GNRX_PROFILE") == "1" and steps > 60 else None


KRX_FEATURES = 4                                     # --sa-krx: random Fourier features per input channel


@torch.no_grad()
def krx_allowed(x: torch.Tensor, q: float, valid: torch.Tensor | None = None, seed: int = 5150) -> torch.Tensor:
    """--sa-krx q: an untrained robust
    kernel RX (random Fourier features of the standardized input, m = 4 per channel, bandwidth sqrt(2c); one global RX
    per image) scores each pixel; the share q of each image with the largest scores is not allowed for a simulated
    anomaly, so that one is not laid over what may be a real one. x (B, c, H, W); returns (B, H, W) bool."""
    B, c, H, W = x.shape
    m = KRX_FEATURES * c
    g = torch.Generator().manual_seed(seed)
    Wf = (torch.randn(c, m, generator=g) / math.sqrt(2 * c)).to(x.device, torch.float32)
    bf = (2 * math.pi * torch.rand(m, generator=g)).to(x.device, torch.float32)
    z = torch.cos(x.float().flatten(2).transpose(1, 2) @ Wf + bf) * math.sqrt(2.0 / m)       # (B, N, m)
    v = None if valid is None else valid.reshape(B, -1, 1).float()
    w = torch.ones_like(z[..., :1]) if v is None else v
    n = w.sum(1, keepdim=True).clamp(min=1)
    mu = (z * w).sum(1, keepdim=True) / n
    zc = (z - mu) * w
    C = zc.transpose(1, 2) @ zc / n + 1e-3 * torch.eye(m, device=x.device)
    d = (torch.linalg.solve(C, zc.transpose(1, 2)).transpose(1, 2) * zc).sum(2)            # (B, N)
    if v is not None:
        d = d.masked_fill(v[..., 0] < 0.5, float("-inf"))
    k = (q * (n[:, 0, 0] if v is not None else torch.full((B,), float(H * W), device=x.device))).long().clamp(min=1)
    thr = torch.stack([d[i].topk(int(k[i])).values[-1] for i in range(B)])
    return (d < thr[:, None]).view(B, H, W)


def train_pack(data, specs, a, device, bank=None, stats=None):
    """G models in one pass (gnrx/packed.py: every layer runs once for all models), each with its own start,
    labeled crops, batches, masks, clipping and Adam state: the models of train() up to rounding.

    data: {material: (X, Y, K)} (standardized crops); specs: [(material, seed)]; bank, stats ({material: (mean,
    std)}): simulated anomalies (--sa; data holds the clean crops then). Returns the trained GNRXNet models (eval)
    and the reconstruction loss every 500 steps, one entry per spec."""
    from gnrx.packed import Packed
    a.model = ALIASES.get(a.model, a.model)
    if a.model == "base":
        raise SystemExit("--pack: the model base is the parity model of the unpacked loop")
    mats = list(dict.fromkeys(m for m, _ in specs))
    if getattr(a, "img_head", False) and not getattr(a, "mixed", False):
        raise SystemExit("--img-head needs image labels (--mixed)")
    edge = getattr(a, "mask_dilate", 0) > 1 or getattr(a, "dist_weight", 0) > 0
    if edge:                                             # dilated / weighted targets (Bozic et al.)
        if bank is not None:
            raise SystemExit("--mask-dilate, --dist-weight: for real pixel labels, not with --sa")
        vc_ = bool(getattr(a, "valid_channel", False))
        data = {m: (X_, edge_targets(Y_, getattr(a, "mask_dilate", 0), getattr(a, "dist_weight", 0.0),
                                     X_[:, -1] > 0.5 if vc_ else None, getattr(a, "dist_max", 1.0)), K_)
                for m, (X_, Y_, K_) in data.items()}
    pool = TP.Pool({m: (data[m][0], data[m][1].float()) for m in mats}, device)
    c, H, W = pool.X.shape[1:]
    kd = bool(getattr(a, "distill", ""))
    if kd:                                               # --distill: the teacher's soft targets, in the pool order
        if getattr(a, "crop", 0) or not getattr(a, "mixed", False):
            raise SystemExit("--distill: whole images with --mixed only")
        soft = {}
        for m in mats:
            t_ = torch.load(a.distill.format(mat=m), weights_only=False)["P"]
            if tuple(t_.shape) != (len(data[m][0]), H, W):
                raise SystemExit(f"--distill {a.distill.format(mat=m)}: targets {tuple(t_.shape)}, training images "
                                 f"{(len(data[m][0]), H, W)}")
            soft[m] = (t_[:, None].float(), torch.zeros(len(t_), 1, 1))
        pool_t = TP.Pool(soft, device)
    S = getattr(a, "crop", 0)
    R = int(getattr(a, "crop_rows", 0) or 0)             # --crop-rows: windows of R whole rows (R x W)
    OFF = torch.stack([crop_offsets(a.steps, a.batch, H, W, S, sd) for _, sd in specs], 1) if S else None
    Hf = H                                               # the height of the training images
    if R:
        if S:
            raise SystemExit("--crop and --crop-rows exclude each other")
        if R >= H:
            raise SystemExit(f"--crop-rows {R}: the training images have only {H} rows")
        OFF = torch.stack([crop_offsets(a.steps, a.batch, H, W, R, sd, W) for _, sd in specs], 1)
    CH, CW = (S, S) if S else ((R, W) if R else (H, W))  # the training window
    if S:                                                # (steps, G, batch, 2)
        H = W = S
    if R:
        H = R
    N, G, batch = H * W, len(specs), a.batch
    synthetic = bank is not None
    sa_img = float(getattr(a, "sa_img", 0.0) or 0.0)     # --sa-img: every image of the batch in the detection loss
    if sa_img > 0 and not synthetic:                    # (half with a simulated anomaly, half clean) plus an image
        raise SystemExit("--sa-img needs --sa")         # loss on the top-k mean, label = simulated mask not empty
    nsa = a.batch // 2                                   # images with a simulated anomaly per batch (--sa)
    lam_r = a.lam_r if a.model in ON_Z else 0.0
    lam_det = 0.0 if getattr(a, "recon_only", False) else 1.0
    vc = bool(getattr(a, "valid_channel", False))       # the last channel: the real pixels (padded images)
    ci = c - vc
    nets, wraps, IDX, MASKS, nls, RHO = [], [], [], [], set(), []
    mixed, PIX, YI = bool(getattr(a, "mixed", False)), [], []
    gh, gw = H // a.patch, W // a.patch
    for mat, seed in specs:                              # the start of train(), model by model
        X, Y, K = data[mat]
        torch.manual_seed(seed)
        labeled = labeled_subset(len(X), a.fraction, seed, K, a.seen_kinds)
        if getattr(a, "labeled_mask", None) is not None:
            labeled = a.labeled_mask.clone()
        L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
        net = maybe_init(build(c, a, seed), a, seed)
        RHO.append(area_rho(a, Y, labeled, X[:, -1] > 0.5 if vc else None, bank[0] if synthetic else None))
        dec = None
        if lam_r > 0:
            dec = torch.nn.Sequential(torch.nn.Conv2d(net.m.df - getattr(net, "bb_dim", 0) * bool(getattr(net, "bb", "")), 32, 1), torch.nn.ReLU(), torch.nn.Conv2d(32, ci, 1))
        gen, mgen = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 77)
        nl = (batch if sa_img > 0 else batch // 2) if synthetic else TP.nl_of(len(L_idx), len(U_idx), batch)
        if synthetic:
            L_idx = U_idx
        if mixed:
            rows_, pix_, yi_ = mixed_rows(Y, labeled, a.steps, batch, gen)
            nl, rows = batch, list(rows_)
            PIX.append(pix_[rows_]); YI.append(yi_[rows_])
        if nl == 0:
            raise SystemExit("this script needs labels (--fraction > 0) or simulated anomalies (--sa)")
        nls.add(nl)
        rows = rows if mixed else []
        for _ in range(0 if mixed else a.steps):
            parts = [L_idx[torch.randint(len(L_idx), (nl,), generator=gen)]]
            if batch - nl:
                parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
            rows.append(torch.cat(parts))
        if S and getattr(a, "crop_defect", 0) > 0 and not synthetic:   # this model's windows (offsets of spec g)
            g_ = len(IDX)
            OFF[:, g_] = defect_offsets(OFF[:, g_], torch.stack(rows), nl, Y, S, a.crop_defect, seed)
        if R and not synthetic:                          # --crop-rows: pixel-labelled defects inside the window
            g_ = len(IDX)
            pdef = getattr(a, "crop_defect", 0) or 1.0
            okm = (pix_ & yi_) if mixed else None
            OFF[:, g_] = defect_offsets(OFF[:, g_], torch.stack(rows), nl, Y, R, pdef, seed, okm)
        IDX.append(torch.stack(rows) + pool.off[mat])
        if lam_r > 0:
            MASKS.append(torch.stack([torch.rand(batch, 1, gh, gw, generator=mgen) < a.ratio for _ in range(a.steps)]))
        nets.append(net)
        wraps.append(TP.CNWrap(net.m, dec).to(device))
    if len(nls) != 1:
        raise ValueError("a pack needs the same labeled share of the batch in every model")
    nl = nls.pop()
    IDX = torch.stack(IDX, 1).to(pool.idx_device)        # (steps, G, batch)
    MASKS = torch.stack(MASKS, 1).to(device) if MASKS else None          # (steps, G, batch, 1, gh, gw)
    if mixed:                                            # (steps, G, batch): pixel loss applies, image label
        PIX, YI = torch.stack(PIX, 1).to(device), torch.stack(YI, 1).to(device).float()
    pick_mode = getattr(a, "crop_pick", "score") if (R and mixed) else ""
    if pick_mode:                                        # defective images with an image label only: which half
        NPICK = (YI > 0) & ~PIX                          # (steps, G, batch)
        pgen = torch.Generator().manual_seed(7000 + specs[0][1])
    msa = getattr(a, "mixed_sa", 0.0) if mixed else 0.0
    lsa_mixed = mixed and getattr(a, "label_sa", 0.0) > 0      # --label-sa with --mixed: every image with pixel labels
    if lsa_mixed:
        if msa > 0:
            raise SystemExit("--label-sa and --mixed-sa exclude each other")
        msa = a.label_sa
    if msa > 0:                                          # --mixed-sa: the bank stays on the CPU (large images)
        Mb2, Tb2, Bb2 = a.msa_bank
        mg = [torch.Generator().manual_seed(5000 + sd) for _, sd in specs]
        MSI = torch.stack([torch.randint(len(Mb2), (a.steps, batch), generator=g_) for g_ in mg], 1)   # (steps, G, b)
        MSON = torch.stack([torch.rand(a.steps, batch, generator=g_) < msa for g_ in mg], 1).to(device)
        sm2 = torch.stack([stats[m][0][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
        ss2 = torch.stack([stats[m][1][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
    elif getattr(a, "mixed_sa", 0) > 0:
        raise SystemExit("--mixed-sa needs --mixed")
    if synthetic:
        Mb, Tb, Bb = (t.to(device) for t in bank)
        SIDX = torch.stack([torch.randint(len(Mb), (a.steps, nsa), generator=torch.Generator().manual_seed(1000 + sd))
                            for _, sd in specs], 1).to(device)                           # (steps, G, nsa)
        st_m = torch.stack([stats[m][0][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
        st_s = torch.stack([stats[m][1][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
    sa_krx, sa_self = float(getattr(a, "sa_krx", 0.0) or 0.0), float(getattr(a, "sa_self", 0.0) or 0.0)
    if (sa_krx > 0 or sa_self > 0) and not synthetic:
        raise SystemExit("--sa-krx and --sa-self act on the simulated anomalies: with --sa")
    if sa_self > 0:                                      # its own generator: without the option nothing changes
        g_self = torch.Generator().manual_seed(6000 + specs[0][1])
    lsa = 0.0 if lsa_mixed else getattr(a, "label_sa", 0.0)
    if lsa > 0:                                          # --label-sa: on the labeled crops (the first nl of a batch)
        if synthetic or vc:
            raise SystemExit("--label-sa: labeled crops (--fraction > 0) without --sa; padded images need --mixed")
        Mb3, Tb3, Bb3 = (t.to(device) for t in a.lsa_bank)
        lg = [torch.Generator().manual_seed(6000 + sd) for _, sd in specs]
        LSI = torch.stack([torch.randint(len(Mb3), (a.steps, nl), generator=g_) for g_ in lg], 1).to(device)
        LSON = torch.stack([torch.rand(a.steps, nl, generator=g_) < lsa for g_ in lg], 1).to(device)  # (steps, G, nl)
        sm3 = torch.stack([stats[m][0][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
        ss3 = torch.stack([stats[m][1][:ci] for m, _ in specs]).to(device).view(G, 1, ci, 1, 1)
    P = Packed(wraps)
    n0 = nets[0]
    df, head_mode, has_head = n0.m.df, n0.head_mode, a.model != "nohead"
    scal = [P[k] for k in ("m.a0", "m.b", "m.t") + (("m.refine.blur_u",) if "m.refine.blur_u" in P.params else ())]
    hp = ([P[k] for k in ("m.head.weight", "m.head.bias")]
          if has_head and getattr(a, "head_lr", 0) > 0 and a.model == "gnrx" else [])
    rest = [v for k, v in P.params.items() if all(v is not q for q in scal + hp)]
    groups = [{"params": rest, "lr": a.lr}, {"params": scal, "lr": 1e-2}] + ([{"params": hp, "lr": a.head_lr}] if hp else [])
    opt = torch.optim.Adam(groups, fused=torch.device(device).type == "cuda")
    lr0 = [g_["lr"] for g_ in opt.param_groups]
    ema = getattr(a, "ema", 0.0)
    shadow = {k: v.detach().clone() for k, v in P.params.items()} if ema > 0 else None
    swa = float(getattr(a, "swa", 0.0) or 0.0)           # --swa f (28 Nov): the uniform mean of the weights after
    if swa > 0 and ema > 0:                              # each step of the last share f of the training
        raise SystemExit("--swa and --ema exclude each other")
    swa_from = int(round((1.0 - min(swa, 1.0)) * a.steps)) if swa > 0 else a.steps + 1
    swa_n = 0
    fnz = getattr(a, "feat_noise", 0.0)
    if fnz > 0:                                          # anomalies in feature space: masks, choices, noise
        FB = feature_mask_bank(H, W).to(device)
        fg = [torch.Generator().manual_seed(3000 + sd) for _, sd in specs]
        FSEL = torch.stack([torch.randint(len(FB), (a.steps, nl), generator=g_) for g_ in fg], 1).to(device)
        FON = torch.stack([torch.rand(a.steps, nl, generator=g_) < a.feat_noise_p for g_ in fg], 1).to(device)
        ngen = torch.Generator(device=device).manual_seed(4000 + specs[0][1])
    a_hi = math.log(a.a_max) if getattr(a, "a_max", 0) > 0 else None
    hist, bad = [[] for _ in range(G)], torch.zeros(G, dtype=torch.long, device=device)
    RHO_T = torch.tensor(RHO, device=device).view(G, 1)
    n_act = torch.zeros(2, G, dtype=torch.long, device=device)    # area hinge active: all steps, the last fifth
    n_all = torch.zeros(2, G, dtype=torch.long, device=device)
    plist = P.param_list()
    dumped = False
    prof = _step_profiler(a.steps, device)               # GNRX_PROFILE=1: operator table of 10 steps (speed work)
    if pick_mode == "score":
        fast_ok = n0.on_z and FAST[0] and head_mode in ("linear", "center") and not n0.split and not n0.bg2
        if not fast_ok or n0.bb or n0.sin_per_level or n0.gate or n0.rff or fnz > 0 or msa > 0 or kd:
            raise SystemExit("--crop-rows with --crop-pick score: the frozen model's path only (fused RX, no "
                             "--backbone, --gate, --rff, --feat-noise, --mixed-sa, --distill)")

        def _pick_score(xc):                             # xc (G, k, c, R, W) -> image scores (G, k), no gradient
            k_ = xc.shape[1]
            vk = xc[:, :, -1] > 0.5 if vc else None
            xi = flatten_lowpass(xc[:, :, :-1] if vc else xc)
            fk = P.call("features", xi)
            vlk = vk.reshape(G * k_, R * W) if vc else None
            pe = lambda v: v.expand(G, k_, 1).reshape(G * k_, 1)
            lg = fast_logit(xi.reshape(G * k_, ci, R, W), fk.reshape(G * k_, df, R, W),
                            pe(torch.exp(P["m.a0"]).view(G, 1, 1)), pe(P["m.t"].view(G, 1, 1)),
                            P["m.head.weight"].view(G, 1, df).expand(G, k_, df).reshape(G * k_, df) if has_head else None,
                            pe(P["m.head.bias"].view(G, 1, 1)) if has_head else 0.0,
                            n0.rx, n0.trim, n0.em_steps, n0.ridge, head_mode == "center",
                            valid=vlk, em_all=n0.em_all).view(G * k_, R, W)
            if n0.refine:
                z = lg.view(G, k_, 1, R, W)
                if n0.m.refine.needs_f:
                    z = torch.cat([z, fk.to(z.dtype)], 2)
                if n0.m.refine.valid:
                    z = torch.cat([z, vlk.view(G, k_, 1, R, W).to(z.dtype)], 2)
                if n0.m.refine.needs_gate:
                    gt_ = contrast_gate(xi.reshape(G * k_, -1, R, W), vlk).to(z.dtype)
                    z = torch.cat([z, gt_.view(G, k_, 1, 1, 1).expand(G, k_, 1, R, W)], 2)
                lg = P.call("refine", z).reshape(G * k_, R, W)
            return image_score(lg, vlk, img_topk(a)).view(G, k_)
    for step in range(a.steps):
        if prof is not None:
            prof.step(step)
        if lr0 and getattr(a, "lr_sched", "const") != "const":
            fac = lr_factor(a, step)
            for g_, l_ in zip(opt.param_groups, lr0):
                g_["lr"] = l_ * fac
        idx = IDX[step].reshape(-1)
        if R:
            o = OFF[step].reshape(G * batch, 2).to(device)
            xf = pool.take(idx)
            if pick_mode and bool(NPICK[step].any()):    # the half with the higher image score (no gradient)
                o = o.clone()
                npk = NPICK[step].reshape(-1)
                if pick_mode == "random":
                    best = (torch.rand(G * batch, generator=pgen) < 0.5).to(device).long() * (Hf - R)
                else:
                    with torch.no_grad():
                        sc = []
                        for oy0 in (0, Hf - R):
                            xc = xf[:, :, oy0:oy0 + R].reshape(G, batch, c, R, W)
                            sc.append(_pick_score(xc).reshape(-1))
                        best = torch.where(sc[1] > sc[0], Hf - R, 0)
                o[:, 0] = torch.where(npk, best.to(o.dtype), o[:, 0])
            x = crop_batch(xf, o[:, 0], o[:, 1], R, W).view(G, batch, c, H, W)
            y = crop_batch(pool.take(idx, "Y"), o[:, 0], o[:, 1], R, W).view(G, batch, H, W)
        elif S:
            o = OFF[step].reshape(G * batch, 2)
            x = crop_batch(pool.take(idx), o[:, 0], o[:, 1], S).view(G, batch, c, H, W)
            y = crop_batch(pool.take(idx, "Y"), o[:, 0], o[:, 1], S).view(G, batch, H, W)
        else:
            x = pool.take(idx).view(G, batch, c, H, W)
            y = pool.take(idx, "Y").view(G, batch, H, W)
        tk = pool_t.take(idx).view(G, batch, H, W) if kd else None
        if not a.no_augment:
            k = aug_k(step, x)
            x, y = TP.dihedral(x, k), TP.dihedral(y, k)
            if kd:
                tk = TP.dihedral(tk, k)
        vm = x[:, :, -1] > 0.5 if vc else None            # (G, batch, H, W) real pixels
        if vc:
            x = x[:, :, :-1]
        x0 = x
        if synthetic:
            si = SIDX[step]
            mk_ = Mb[si].to(x.dtype)[:, :, None]                                         # (G, nsa, 1, H, W)
            if vc:
                mk_ = mk_ * vm[:, :nsa, None].to(x.dtype)
            if sa_krx > 0:                               # not where an untrained kernel RX already sees an anomaly
                okr = krx_allowed(x[:, :nsa].reshape(G * nsa, ci, H, W), sa_krx,
                                  None if vm is None else vm[:, :nsa].reshape(G * nsa, H, W))
                mk_ = mk_ * okr.view(G, nsa, 1, H, W).to(x.dtype)
            tex = (Tb[si].to(x.dtype) / 255.0 - st_m) / st_s
            if sa_self > 0:                              # structural anomalies: a displaced copy of the image itself
                sel = (torch.rand(G, nsa, generator=g_self) < sa_self).to(x.device)
                dy, dx = (int(v) for v in torch.randint(H // 4, 3 * H // 4 + 1, (2,), generator=g_self))
                kr = int(torch.randint(4, (1,), generator=g_self)) if H == W else 0
                src = torch.rot90(torch.roll(x[:, :nsa], shifts=(dy, dx % W), dims=(-2, -1)), kr, dims=(-2, -1))
                tex = torch.where(sel[..., None, None, None], src, tex)
            beta = Bb[si].to(x.dtype).view(G, nsa, 1, 1, 1)
            x = torch.cat([x[:, :nsa] * (1 - mk_) + mk_ * ((1 - beta) * tex + beta * x[:, :nsa]), x[:, nsa:]], 1)
            y = torch.cat([mk_[:, :, 0], y[:, nsa:] * 0], 1)
        if lsa > 0:                                      # the real mask and the simulated one together
            si3 = LSI[step]
            mk3 = Mb3[si3].to(x.dtype)[:, :, None] * LSON[step][..., None, None, None].to(x.dtype)   # (G, nl, 1, H, W)
            tex3 = (Tb3[si3].to(x.dtype) / 255.0 - sm3) / ss3
            beta3 = Bb3[si3].to(x.dtype).view(G, nl, 1, 1, 1)
            x = torch.cat([x[:, :nl] * (1 - mk3) + mk3 * ((1 - beta3) * tex3 + beta3 * x[:, :nl]), x[:, nl:]], 1)
            y = torch.cat([torch.maximum(y[:, :nl], mk3[:, :, 0].to(y.dtype)), y[:, nl:]], 1)
        msa_img = None
        if msa > 0:                                      # simulated anomalies on images without a defect
            si2 = MSI[step].reshape(-1)
            on = MSON[step] & PIX[step] & ((YI[step] <= 0) | lsa_mixed)                 # (G, batch)
            mk2 = Mb2[si2][:, :H, :W].to(device=x.device, dtype=x.dtype).view(G, batch, 1, H, W)
            mk2 = mk2 * on[..., None, None, None].to(x.dtype)
            if vc:
                mk2 = mk2 * vm[:, :, None].to(x.dtype)
            tex2 = Tb2[si2][:, :ci, :H, :W].to(device=x.device, dtype=x.dtype).view(G, batch, ci, H, W)
            tex2 = (tex2 / 255.0 - sm2) / ss2
            beta2 = Bb2[si2].to(device=x.device, dtype=x.dtype).view(G, batch, 1, 1, 1)
            x = x * (1 - mk2) + mk2 * ((1 - beta2) * tex2 + beta2 * x)
            y = torch.maximum(y, mk2[:, :, 0].to(y.dtype))
            msa_img = mk2.flatten(2).amax(2) > 0                                           # (G, batch)
        x = flatten_lowpass(x)                          # --flatten: after the simulated anomalies, as at inference
        xl = x[:, :nl]
        f = P.call("features", xl)                                                       # (G, nl, df, H, W)
        if n0.bb:                                        # --backbone: the frozen channels (no parameters, no gradient)
            gb = bb_features(xl.reshape(G * nl, *xl.shape[2:]), n0.bb, n0.bb_stage, n0.bb_dim)
            f = torch.cat([f, gb.view(G, nl, n0.bb_dim, H, W).to(f.dtype)], 2)
        if n0.sin_per_level:
            f = torch.where(n0.sin_mask.to(f.device), torch.sin(f), f)
        if n0.gate:
            v = xl.flatten(3).var(3).mean(2).view(G, nl, 1, 1, 1)
            f = f * (v / (v + n0.gate ** 2))
        yi_step = YI[step] if mixed else None
        if mixed and R:                                  # --crop-rows: a pixel-labelled window is defective only
            yc = (y[:, :nl].flatten(2).amax(2) > 0).to(yi_step.dtype)        # if its mask is
            yi_step = torch.where(PIX[step], yc, yi_step)
        if msa_img is not None:                          # an image with a simulated anomaly has a defect
            yi_step = torch.maximum(yi_step, msa_img.to(yi_step.dtype))
        if fnz > 0:                                      # anomalies in feature space on images without a pixel
            ok = FON[step]                               # anomaly label (all images with --sa)
            if not synthetic:
                ok = ok & (y[:, :nl].flatten(2).amax(2) <= 0)
                if mixed:
                    ok = ok & PIX[step][:, :nl]
            M = FB[FSEL[step]].to(f.dtype) * ok[..., None, None].to(f.dtype)          # (G, nl, H, W)
            if vc:
                M = M * vm[:, :nl].to(f.dtype)
            sd_ = f.detach().flatten(3).std(3)[..., None, None]                         # (G, nl, df, 1, 1)
            eps = torch.randn(f.shape, generator=ngen, device=f.device, dtype=f.dtype)
            f = f + fnz * sd_ * eps * M[:, :, None]
            y = torch.cat([torch.maximum(y[:, :nl], M.to(y.dtype)), y[:, nl:]], 1)
            if mixed:
                yi_step = torch.maximum(yi_step, (M.flatten(2).amax(2) > 0).to(yi_step.dtype))
        A, T = torch.exp(P["m.a0"]).view(G, 1, 1), P["m.t"].view(G, 1, 1)
        fast = n0.on_z and FAST[0] and head_mode in ("linear", "center") and not n0.split and not n0.bg2
        vl = vm[:, :nl].reshape(G * nl, N) if vc else None                            # (G nl, N)
        if n0.rff:                                       # [x; phi(x)] for the RX; the seed draws phi
            xr = torch.stack([nets[g_].rx_input(xl[g_], None if vl is None else vl.view(G, nl, N)[g_])
                              for g_ in range(G)])
        else:
            xr = xl
        cr = xr.shape[2]
        if fast:                                         # the fused computation, one row of a, t, head per image
            per = lambda v: v.expand(G, nl, 1).reshape(G * nl, 1)
            logit = fast_logit(xr.reshape(G * nl, cr, H, W), f.reshape(G * nl, df, H, W), per(A), per(T),
                               P["m.head.weight"].view(G, 1, df).expand(G, nl, df).reshape(G * nl, df) if has_head else None,
                               per(P["m.head.bias"].view(G, 1, 1)) if has_head else 0.0,
                               n0.rx, n0.trim, n0.em_steps, n0.ridge, head_mode == "center",
                               valid=vl, em_all=n0.em_all).view(G * nl, H, W)
        elif n0.on_z:
            Zn = torch.cat([xr, f], 2).flatten(3).transpose(2, 3).reshape(G * nl, N, cr + df)
        else:
            Zn = xl.flatten(3).transpose(2, 3).reshape(G * nl, N, c)
        ff = f.flatten(3).transpose(2, 3)                                                # (G, nl, N, df)
        st = {} if head_mode in ("center", "white", "addc") else None
        if has_head:
            hw, hb = P["m.head.weight"].view(G, df), P["m.head.bias"].view(G, 1, 1)

        def head():
            return bound(head_raw())

        def head_raw():
            if not has_head:
                return 0.0
            if head_mode in ("center", "addc"):
                h = torch.einsum("gbnd,gd->gbn", ff - st["mu"].view(G, nl, 1, -1)[..., cr:], hw) + hb
                return F.softplus(h) - LOG2 if head_mode == "addc" else h
            if head_mode == "white":
                return torch.einsum("gbdn,gd->gbn", st["W"].view(G, nl, cr + df, N)[:, :, cr:], hw) + hb
            h = torch.einsum("gbnd,gd->gbn", ff, hw) + hb
            return F.softplus(h) - LOG2 if head_mode == "add" else h

        def fn(u):                                       # u (G nl, N) -> logit (G nl, N)
            return (A * torch.log1p(u.view(G, nl, N)) - T + head()).reshape(G * nl, N)
        if fast:
            pass
        elif n0.on_z:
            logit = fn(rx_image(Zn, n0.rx, fn, n0.trim, n0.em_steps, n0.ridge, n0.split, None, st,
                                valid=vl, em_all=n0.em_all, bg2=n0.bg2)).view(G * nl, H, W)
        elif n0.rx == "plain":
            logit = fn(TC.in_crop_rx(xl.reshape(G * nl, c, H, W), n0.m.pixel_ridge)).view(G * nl, H, W)
        else:
            logit = fn(rx_image(Zn, n0.rx, fn, n0.trim, n0.em_steps, n0.m.pixel_ridge, 0, None, st)).view(G * nl, H, W)
        if n0.refine:                                    # --refine on each model's logit maps (and features)
            z = logit.view(G, nl, 1, H, W)
            if n0.m.refine.needs_f:
                z = torch.cat([z, f.to(z.dtype)], 2)
            if n0.m.refine.valid:
                z = torch.cat([z, vl.view(G, nl, 1, H, W).to(z.dtype)], 2)
            if n0.m.refine.needs_gate:                   # --refine headg: the contrast gate of each image
                gt_ = contrast_gate(xl.reshape(G * nl, -1, H, W), vl).to(z.dtype)
                z = torch.cat([z, gt_.view(G, nl, 1, 1, 1).expand(G, nl, 1, H, W)], 2)
            logit = P.call("refine", z).reshape(G * nl, H, W)
        log_P = F.logsigmoid(logit)
        Pm = log_P.exp()
        keep = None if vl is None else vl.view(G * nl, H, W)
        if mixed:                                        # defective images without pixel labels: no pixel loss
            pk = PIX[step].reshape(G * nl)[:, None, None]
            keep = pk.expand(G * nl, H, W) if keep is None else keep & pk
        lp = log_P if keep is None else torch.where(keep, log_P, torch.full_like(log_P, -30.0))
        vr = None if vl is None else vl.view(G * nl, H, W)           # total variation and area: real pixels only
        ar = area_share(Pm, vr).view(G, nl)
        on = PIX[step].float() if mixed else torch.ones_like(ar)      # the area prior where pixel labels apply
        yl = y[:, :nl].reshape(G * nl, H, W)
        if edge:                                         # labels and weights of the edge targets
            lab = (yl > 0).to(lp.dtype)
            wpx = torch.where(lab > 0, yl.to(lp.dtype), torch.ones_like(lp))
            bce = -(wpx * (lab * lp + (1 - lab) * log1mexp(lp))).flatten(1).mean(1)
            pix = 0.5 * (bce + dice_loss(lp.exp(), lab, PIXEL_EPS))
        else:
            pix = pixel_loss(lp, yl)
        per = (pix + a.lam_tv * tv2d_real(Pm, vr)
               + a.lam_area * (F.relu(ar - RHO_T) * on).reshape(G * nl))
        if kd:                                           # --distill: BCE to the soft targets on every real pixel
            tt = tk[:, :nl].reshape(G * nl, H, W).to(log_P.dtype)
            ce = -(tt * log_P + (1 - tt) * F.logsigmoid(-logit))          # log(1 - P), stably
            if vr is not None:
                ce = (ce * vr.to(ce.dtype)).flatten(1).sum(1) / vr.flatten(1).sum(1).clamp(min=1)
            else:
                ce = ce.flatten(1).mean(1)
            per = per + a.lam_kd * ce
        with torch.no_grad():
            act = ((ar > RHO_T).float() * on).sum(1).long()
            cnt = on.sum(1).long()
            n_act[0] += act; n_all[0] += cnt
            if step >= a.steps - a.steps // 5:
                n_act[1] += act; n_all[1] += cnt
        if mixed:                                        # the image loss on the top-k mean of the logits
            isc = image_score(logit, vl, img_topk(a))
            if n0.img_head:                              # --img-head: plus the learned score of pooled maps
                q = image_stats(logit.reshape(G * nl, N), f.reshape(G * nl, df, N).to(logit.dtype), vl)
                isc = isc + P.call("imghead", q.view(G, nl, -1)).reshape(G * nl)
            per = per + a.lam_img * F.binary_cross_entropy_with_logits(isc, yi_step.reshape(G * nl), reduction="none")
        elif sa_img > 0:                                 # --sa-img: the image loss of --mixed on simulated anomalies
            isc = image_score(logit, vl, img_topk(a))
            yi_sa = (y[:, :nl].flatten(2).amax(2) > 0).to(isc.dtype).reshape(G * nl)
            per = per + sa_img * F.binary_cross_entropy_with_logits(isc, yi_sa, reduction="none")
        loss = per.view(G, nl).mean(1)                   # per model
        if lam_det != 1.0:                               # --recon-only: the detection loss has weight 0
            loss = loss * lam_det
        if lam_r > 0:
            hid = F.interpolate(MASKS[step].reshape(G * batch, 1, gh, gw).float(), size=(H, W), mode="nearest")
            hid = hid.view(G, batch, 1, H, W)
            xr = P.call("recon", x * (1.0 - hid))
            if vc:                                       # the loss on real hidden pixels only
                hid = hid * vm[:, :, None].to(hid.dtype)
            l_r = (((xr - x0) ** 2) * hid).flatten(1).sum(1) / (hid.flatten(1).sum(1) * ci).clamp(min=1.0)
            loss = loss + lam_r * l_r
            if step % 500 == 0:
                for g, v in enumerate(l_r.detach().tolist()):
                    hist[g].append(round(v, 4))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        with torch.no_grad():                            # per-model clipping, as clip_grad_norm_ on each model
            gs = [p_.grad for p_ in plist if p_.grad is not None]
            norm = torch.stack([g_.reshape(G, -1).pow(2).sum(1) for g_ in gs]).sum(0).sqrt()
            coef = (1.0 / (norm + 1e-6)).clamp(max=1.0)
            nonfinite = ~torch.isfinite(norm) | ~torch.isfinite(loss.detach())
            if DUMP_NONFINITE and not dumped and bool(nonfinite.any()):    # diagnosis: the first such step
                dumped = True
                _dump_nonfinite(step, specs, a, P, nonfinite, loss, norm, logit, x0, y, vm, G, nl, H, W,
                                None if MASKS is None else MASKS[step])
            for g_ in gs:
                g_.mul_(coef.view(-1, *([1] * (g_.dim() - 1))))
                if SKIP_NONFINITE[0]:                    # that model's step is skipped (zero gradient; Adam state
                    g_.masked_fill_(nonfinite.view(-1, *([1] * (g_.dim() - 1))), 0.0)   # stays finite)
            bad += nonfinite.long()
        opt.step()
        with torch.no_grad():
            P["m.a0"].clamp_(min=-3.0, max=a_hi); P["m.b"].clamp_(min=0.0, max=0.0)
            if ema > 0:                                  # the moving average of the weights (--ema)
                dcy = min(ema, (1.0 + step) / (10.0 + step))
                for k_, v_ in P.params.items():
                    shadow[k_].lerp_(v_.detach(), 1.0 - dcy)
            if step >= swa_from:                         # --swa: running uniform mean of the iterates
                swa_n += 1
                if swa_n == 1:
                    shadow = {k_: v_.detach().clone() for k_, v_ in P.params.items()}
                else:
                    for k_, v_ in P.params.items():
                        shadow[k_].add_((v_.detach() - shadow[k_]) / swa_n)
    if shadow is not None:                               # the averaged weights are the model
        with torch.no_grad():
            for k_, v_ in P.params.items():
                v_.copy_(shadow[k_])
    P.unpack(wraps)                                      # the trained weights go back into nets[g].m
    share = (n_act.double() / n_all.clamp(min=1).double()).cpu()
    for g, net in enumerate(nets):
        net.nonfinite_steps = int(bad[g])
        net.area_rho = RHO[g]
        net.area_hinge_share = share[:, g].tolist()
        net.to(device).eval()
    return nets, hist


# GNRX_DUMP_NONFINITE=path: the packed training saves the first step with a non-finite loss or gradient norm (its
# batch before the simulated anomalies, the masks of the reconstruction, the weights before the step, the per-parameter
# gradient norms) to path.
DUMP_NONFINITE = os.environ.get("GNRX_DUMP_NONFINITE", "")


def _dump_nonfinite(step, specs, a, P, nonfinite, loss, norm, logit, x0, y, vm, G, nl, H, W, masks):
    gn = {k: (v.grad.reshape(G, -1).double().pow(2).sum(1).sqrt().cpu() if v.grad is not None else None)
          for k, v in P.params.items()}
    lg = logit.detach().view(G, nl, H, W)
    torch.save({"step": step, "specs": specs, "args": {k: v for k, v in vars(a).items()
                                                       if isinstance(v, (int, float, str, bool, list, type(None)))},
                "nonfinite": nonfinite.cpu(), "loss": loss.detach().cpu(), "norm": norm.cpu(), "grad norms": gn,
                "logit finite": torch.isfinite(lg).flatten(2).all(2).cpu(),
                "logit min": lg.flatten(2).nan_to_num(0.0).amin(2).cpu(), "logit max": lg.flatten(2).nan_to_num(0.0).amax(2).cpu(),
                "params": {k: v.detach().cpu().clone() for k, v in P.params.items()},
                "x": x0.detach().cpu(), "y": y.detach().cpu(), "nl": nl, "valid": None if vm is None else vm.cpu(),
                "masks": None if masks is None else masks.cpu()},
               DUMP_NONFINITE)
    print(f"non-finite step {step}: dumped to {DUMP_NONFINITE}; models {nonfinite.nonzero()[:, 0].tolist()}, "
          f"loss {loss.detach().tolist()}, norm {norm.tolist()}", flush=True)


@torch.no_grad()
def smooth_maps(s: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur (sigma in pixels, kernel of 4 sigma + 1, reflected borders) of score maps s (n, H, W), in
    chunks of 64 maps."""
    if sigma <= 0:
        return s
    r = max(1, int(round(2 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32).pow(2) / (2 * sigma ** 2))
    k = (k / k.sum()).to(s.device, s.dtype)             # on the device of the maps (GPU in postproc_eval)
    out = []
    for i in range(0, len(s), 64):
        x = s[i:i + 64, None]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        out.append(x[:, 0])
    return torch.cat(out)


def predict(net, X, device):
    if net.model == "base":
        return TC.predict(net.m, X, device)
    t0 = time.time()
    H, W = X.shape[2:]
    bs = max(1, int(50 * (64 / X.shape[-1]) ** 2))
    call = net.infer if len(X) >= 4 * bs else net        # a graph pays off only over several batches
    s = torch.cat([call(X[i:i + bs].to(device)).view(-1, H, W).float().cpu() for i in range(0, len(X), bs)])
    return s, (time.time() - t0) / len(X)


@torch.no_grad()
def numeric_checks(net, Xt, Yt, device, n64: int = 50, steps: int = 0) -> dict:
    """Numerical checks of a trained model on the test crops Xt (n, c, H, W), Yt (n, H, W).

    nonfinite scores      non-finite logits on the test crops
    cond max, cond bound  largest condition number of a regularized covariance (last pass, float64 eigenvalues)
                          and its bound D / ridge + 1
    logit min, logit max  range of the logits; flagged clean: share of P > 0.5 on the crops without anomalies
    f64 ...               the first n64 crops with the model and the data in float64: largest logit difference to
                          float32 and the AUPRC difference
    stress                per stress input: finite, and the share of positions with P > 0.5
        constant          every value 0.3;  nearly constant: 0.3 + noise of 1e-6
        saturated         test crops clipped from above at their own 70% quantile (30% of the values saturated)
        spike             one position at 1e4;  raw scale: 50 x + 120
    gate                  False if a hard check fails (listed in "gate fails"): any non-finite score, stress output
                          or training step; a condition number above the bound; float32 and float64 apart by more
                          than GATE; a flagged position on the constant crop; an error in a forward pass (a
                          non-finite covariance cannot be factorized: "error")
    """
    H, W = Xt.shape[2:]
    bs = max(1, int(50 * (64 / Xt.shape[-1]) ** 2))
    dev = torch.device(device)

    def logits(model, X):
        return torch.cat([model(X[i:i + bs].to(dev)).cpu() for i in range(0, len(X), bs)])

    conds, parts = [], []
    net.info = {}
    try:
        for i in range(0, len(Xt), bs):
            net.info.clear()
            parts.append(net(Xt[i:i + bs].to(dev)).float().cpu())
            if "C" in net.info:
                ev = torch.linalg.eigvalsh(net.info["C"].double().cpu())
                conds.append((ev[:, -1] / ev[:, 0].clamp(min=1e-300)).max())
    except RuntimeError as e:                            # e.g. the Cholesky factorization of a non-finite matrix
        return {"gate": False, "gate fails": ["error in the forward pass on the test crops"], "error": str(e)[:200],
                "nonfinite steps": int(getattr(net, "nonfinite_steps", 0))}
    finally:
        net.info = None
    s = torch.cat(parts)
    P = torch.sigmoid(s)
    clean = Yt.flatten(1).sum(1) == 0
    vc = int(getattr(net, "valid_channel", False))      # a valid-pixel channel is not part of z
    D = (0 if getattr(net, "rff_only", False) else Xt.shape[1] - vc) + rff_dim(net) + (net.m.df if net.on_z else 0)
    r = {"nonfinite scores": int((~torch.isfinite(s)).sum()), "nonfinite steps": int(getattr(net, "nonfinite_steps", 0)),
         "cond max": float(max(conds)) if conds else None, "cond bound": D / net.ridge + 1, "cond bound counts phi": True,
         "logit min": float(s.min()), "logit max": float(s.max()),
         "flagged clean": float((P[clean] > 0.5).float().mean()) if bool(clean.any()) else None}
    if bool(clean.any()):                                # the worst test crop without anomalies
        fc = (P[clean] > 0.5).float().mean(1)
        r["flagged clean max"], r["clean crops over half flagged"] = float(fc.max()), int((fc > 0.5).sum())
    n = min(n64, len(Xt), max(4, int(n64 * (64 / Xt.shape[-1]) ** 2)))     # float64: the same weights and crops
    net64 = copy.deepcopy(net).double()
    y = Yt[:n].flatten(1)
    try:
        s64 = logits(net64, Xt[:n].double())
        r["f64 max logit diff"] = float((s[:n].double() - s64).abs().max())
        r["f64 AUPRC diff"] = float(abs(auprc(s[:n], y) - auprc(s64.float(), y))) if bool(y.any()) else 0.0
    except RuntimeError:
        r["f64 max logit diff"] = r["f64 AUPRC diff"] = float("inf")
    del net64
    g = torch.Generator().manual_seed(0)
    base = Xt[:4].clone()
    vch = base[:, -1:] if vc else None                   # the stress crops keep the real pixels of their source
    if vc:
        base = base[:, :-1]
    spike = base[:1].clone()
    spike[0, :, H // 2, W // 2] = 1e4
    stress = {"constant": torch.full_like(base[:1], 0.3),
              "nearly constant": 0.3 + 1e-6 * torch.randn(base[:1].shape, generator=g),
              "saturated": torch.minimum(base, base.flatten(1).quantile(0.7, dim=1).view(-1, 1, 1, 1)),
              "spike": spike, "raw scale": base * 50.0 + 120.0}
    r["stress"] = {}
    for k, xs in stress.items():
        if vc:
            xs = torch.cat([xs, vch[:len(xs)].to(xs.dtype)], 1)
        try:
            ls = logits(net, xs)
            r["stress"][k] = {"finite": bool(torch.isfinite(ls).all()),
                              "flagged": float((torch.sigmoid(ls) > 0.5).float().mean())}
        except RuntimeError:
            r["stress"][k] = {"finite": False, "flagged": 1.0}
    fails = []
    if r["nonfinite scores"]:
        fails.append("non-finite scores")
    if r["nonfinite steps"] > GATE["skipped steps"] * steps:           # steps = 0 (unknown): none may be skipped
        fails.append("too many skipped training steps")
    if not all(v["finite"] for v in r["stress"].values()):
        fails.append("non-finite output on a stress crop")
    if r["cond max"] is not None and r["cond max"] > GATE["cond tolerance"] * r["cond bound"]:
        fails.append("condition number above its bound")
    if not (r["f64 max logit diff"] <= GATE["f64 logit"] and r["f64 AUPRC diff"] <= GATE["f64 AUPRC"]):
        fails.append("float32 and float64 differ")
    if r["stress"]["constant"]["finite"] and r["stress"]["constant"]["flagged"] > 0:
        fails.append("positions flagged on a constant crop")
    r["gate"], r["gate fails"] = not fails, fails
    return r


class HistAP:
    """Average precision from histograms of the logits (0.005 wide bins from -80 to 160; scores in one bin count as
    tied), so hundreds of whole images need no sorting of all their positions."""

    def __init__(self, lo: float = -80.0, hi: float = 160.0, bins: int = 48000):
        self.lo, self.hi, self.bins = lo, hi, bins
        self.pos, self.neg = torch.zeros(bins, dtype=torch.float64), torch.zeros(bins, dtype=torch.float64)

    def add(self, s: torch.Tensor, y: torch.Tensor):
        s = torch.nan_to_num(s.flatten().double(), nan=self.lo, posinf=self.hi, neginf=self.lo).clamp(self.lo, self.hi)
        idx = ((s - self.lo) / (self.hi - self.lo) * (self.bins - 1)).round().long()
        y = y.flatten().bool()
        self.pos += torch.bincount(idx[y], minlength=self.bins).double()
        self.neg += torch.bincount(idx[~y], minlength=self.bins).double()

    def ap(self) -> float:
        tp, fp = self.pos.flip(0).cumsum(0), self.neg.flip(0).cumsum(0)
        if float(tp[-1]) == 0:
            return float("nan")
        keep = self.pos.flip(0) > 0                       # recall rises only in bins that hold positives
        return float(((self.pos.flip(0) / tp[-1]) * (tp / (tp + fp).clamp(min=1)))[keep].sum())


_EXTRA = {}          # extra-test files already loaded in this process


@torch.no_grad()
def extra_test(net, path, mean, std, device) -> dict:
    """Scores of the trained model on the test images of another file (X float16 in 0-1, Y), standardized with the
    mean and std of the model's training set. Images of any size; one global RX per image, as always."""
    if path not in _EXTRA:                               # loaded once per process (all models of a pack)
        try:                                             # mapped: the workers share the pages of a large file
            d = torch.load(path, weights_only=False, mmap=True)
        except (RuntimeError, ValueError, TypeError):
            d = torch.load(path, weights_only=False)
        _EXTRA[path] = (d["X"], d["Y"])
    X, Y = _EXTRA[path]
    n, W = len(X), X.shape[-1]
    bs = max(1, int(50 * (64 / W) ** 2))
    h, bad, fl, t0 = HistAP(), 0, [], time.time()
    mean, std = mean.float().view(1, -1, 1, 1), std.float().view(1, -1, 1, 1)
    call = net.infer if n >= 4 * bs else net             # a graph pays off only over several batches
    try:
        for i in range(0, n, bs):
            sc = call(((X[i:i + bs].float() - mean) / std).to(device)).float().cpu()
            y = Y[i:i + bs].flatten(1)
            bad += int((~torch.isfinite(sc)).sum())
            h.add(sc, y)
            fl += [(float(f), bool(c)) for f, c in zip((sc > 0).float().mean(1), y.sum(1) == 0)]
    except RuntimeError as e:
        return {"error": str(e)[:200], "images": n, "side": W}
    clean = [f for f, c in fl if c]
    return {"AUPRC": h.ap(), "images": n, "side": W, "anomalous share": float(Y.float().mean()), "nonfinite": bad,
            "flagged clean mean": sum(clean) / len(clean) if clean else None,
            "flagged clean max": max(clean) if clean else None,
            "clean images over half flagged": sum(f > 0.5 for f in clean),
            "flagged all mean": sum(f for f, _ in fl) / n, "seconds per image": (time.time() - t0) / n}


def result_name(a) -> str:
    model = ALIASES.get(a.model, a.model)
    arch = f"({getattr(a, 'levels', 3)} levels){TP.ARCH_TAG()}"
    rx = {"plain": "plain RX", "robust": "robust RX", "em": "EM RX"}[a.rx]
    rx += f" trim{a.trim:g}" if a.trim != 0.95 and a.rx != "plain" else ""
    rx += f" em{a.em_steps}" if a.em_steps != 1 and a.rx == "em" else ""
    rx += " block ridge" if a.ridge_mode == "block" and model in ON_Z else ""
    if model in ON_Z:                                    # options of the tuning screen
        rx += f" act-{a.act}" if getattr(a, "act", "gelu") != "gelu" else ""
        rx += f" sin{a.sin_per_level}" if getattr(a, "sin_per_level", 0) else ""
        rx += f" gate{a.gate:g}" if getattr(a, "gate", 0) else ""
        rx += f" win{a.rx_window}" if getattr(a, "rx_window", 0) else ""
        rx += f" rff{a.rff}" if getattr(a, "rff", 0) else ""
        rx += " rffonly" if getattr(a, "rff_only", False) else ""
        rx += f" rffmap{a.rff_map}" if getattr(a, "rff_map", 0) else ""
        rx += (f" imap-{a.input_map}" if getattr(a, "input_map", "rx") != "rx" and not getattr(a, "rff_map", 0)
               and not getattr(a, "rff", 0) else "")
        rx += " ds" if getattr(a, "block", "plain") == "ds" else ""
        rx += f"x{a.rff_scale:g}" if getattr(a, "rff", 0) and getattr(a, "rff_scale", 1.0) != 1.0 else ""
        rx += " orf" if getattr(a, "rff", 0) and getattr(a, "rff_kind", "rff") == "orf" else ""
        rx += f" lr{a.rff_rank}" if getattr(a, "rff", 0) and getattr(a, "rff_rank", 0) else ""
        rx += f" crop{a.crop}" if getattr(a, "crop", 0) else ""
        rx += f" rows{a.crop_rows}" if getattr(a, "crop_rows", 0) else ""
        rx += " pickrand" if getattr(a, "crop_rows", 0) and getattr(a, "crop_pick", "score") == "random" else ""
        rx += f" ridge{a.ridge:g}" if getattr(a, "ridge", RIDGE) != RIDGE else ""
        rx += f" amax{a.a_max:g}" if getattr(a, "a_max", 0) > 0 else ""
        rx += f" ref-{a.refine}" if getattr(a, "refine", "none") != "none" else ""
        rx += f" rh{a.refine_hidden}" if getattr(a, "refine_hidden", 4) != 4 else ""
        rx += f" seg{a.seg_split}" if getattr(a, "seg_split", None) is not None else ""
        rx += f" cdef{a.crop_defect:g}" if getattr(a, "crop_defect", 0) > 0 else ""
        rx += f" mixed{a.lam_img:g}" if getattr(a, "mixed", False) else ""
        rx += f" msa{a.mixed_sa:g}" if getattr(a, "mixed_sa", 0) > 0 else ""
        rx += f" lsa{a.label_sa:g}" if getattr(a, "label_sa", 0) > 0 else ""
        rx += f" top{a.img_topk}" if getattr(a, "img_topk", 0) else ""
    if model == "gnrx":
        rx += {"linear": "", "add": " head+", "center": " head-c", "white": " head-w", "addc": " head-c+"}[getattr(a, "head_mode", "linear")]
        rx += f" hlr{a.head_lr:g}" if getattr(a, "head_lr", 0) > 0 else ""
        rx += f" hstd{a.head_std:g}" if getattr(a, "head_std", 0) > 0 else ""
        rx += f" hb{a.head_bound:g}" if getattr(a, "head_bound", 0) > 0 else ""
        bbn = getattr(a, "backbone", "") or ""
        rx += f" bb-{bbn}{getattr(a, 'bb_stage', 3)}-{getattr(a, 'bb_dim', 16)}" if bbn not in ("", "none") else ""
    kinds = f" kinds{''.join(map(str, a.seen_kinds))}" if a.seen_kinds else ""
    st = f" {a.epochs:g} epochs" if getattr(a, "epochs", 0) else (f" {a.steps} steps" if a.steps != 3000 else "")
    aug = " noaug" if a.no_augment else ""
    g = "GN-RX" if model == "gnrx" else "GN-RX no head"
    if a.steps == 0:                                     # head = 0: RX on the input with the ridge of the paper
        return f"RX on the input [train_gnrx] {rx} 0%" if model in ("head", "base") else f"{g} untrained {arch} {rx} 0%"
    if model == "base":
        return f"CN-RX b=0 [train_gnrx] {arch}{kinds}{aug}{st} {a.fraction:.0%}"
    if model == "head":
        return f"RX + head [train_gnrx] {arch} {rx}{kinds}{aug}{st} {a.fraction:.0%}"
    lr = f" R{a.lam_r:g}" if a.lam_r != 0.1 else ""
    lr += f" tv{a.lam_tv:g}" if getattr(a, "lam_tv", 0.01) != 0.01 else ""       # loss options (2026-11-16)
    lr += f" saimg{a.sa_img:g}" if getattr(a, "sa_img", 0) > 0 else ""             # --sa-img (30 Nov)
    lr += " bg2" if getattr(a, "bg2", False) else ""                                # --bg2 (30 Nov)
    lr += f" fence{a.trim_fence:g}" if getattr(a, "trim_fence", 0) > 0 else ""       # --trim-fence (30 Nov)
    lr += f" contam{a.contaminate:g}" if getattr(a, "contaminate", 0) > 0 else ""    # --contaminate (30 Nov)
    lr += f" sakrx{a.sa_krx:g}" if getattr(a, "sa_krx", 0) > 0 else ""             # --sa-krx (30 Nov)
    lr += f" saself{a.sa_self:g}" if getattr(a, "sa_self", 0) > 0 else ""          # --sa-self (30 Nov)
    lr += " pseudo" if getattr(a, "pseudo", "") else ""                              # --pseudo (30 Nov)
    lr += f" area{a.lam_area:g}" if getattr(a, "lam_area", 1.0) != 1.0 else ""
    lr += f" rho{a.rho:g}" if getattr(a, "rho", 0.10) != 0.10 and getattr(a, "rho_rule", "fixed") == "fixed" else ""
    lr += f" rho-data+{a.rho_margin:g}" if getattr(a, "rho_rule", "fixed") == "data" else ""
    lr += f" ema{a.ema:g}" if getattr(a, "ema", 0) > 0 else ""                  # training options
    lr += f" swa{a.swa:g}" if getattr(a, "swa", 0) > 0 else ""                  # --swa (28 Nov)
    lr += " cos" if getattr(a, "lr_sched", "const") == "cosine" else ""
    lr += f" fn{a.feat_noise:g}p{a.feat_noise_p:g}" if getattr(a, "feat_noise", 0) > 0 else ""
    lr += f" dil{a.mask_dilate}" if getattr(a, "mask_dilate", 0) > 1 else ""
    lr += f" dw{a.dist_weight:g}" if getattr(a, "dist_weight", 0) > 0 else ""
    lr += f"m{a.dist_max:g}" if getattr(a, "dist_weight", 0) > 0 and getattr(a, "dist_max", 1.0) != 1.0 else ""
    lr += " emall" if getattr(a, "em_all", False) else ""                       # architecture
    lr += f" pyr{a.pyramid}" if getattr(a, "pyramid", 1) > 1 else ""
    lr += " dil" if getattr(a, "dilate", False) else ""
    lr += " imghead" if getattr(a, "img_head", False) else ""
    lr += f" tn{a.trim_nbhd}" if (getattr(a, "trim_nbhd", 0) or 0) > 1 else ""    # --trim-nbhd (27 Nov)
    lr += f" fl{a.flatten:g}" if (getattr(a, "flatten", 0) or 0) > 0 else ""       # --flatten (28 Nov)
    lr += " init" if getattr(a, "init", "") else ""                            # warm start (25 Nov)
    lr += f" kd{a.lam_kd:g}" if getattr(a, "distill", "") else ""            # distillation (25 Nov)
    lr += f" lblur{a.learn_blur:.3g}" if getattr(a, "learn_blur", 0) else ""  # learned smoothing (25 Nov)
    lr += " smooth-auto-off" if getattr(a, "smooth_map", "off") == "auto" and not getattr(a, "learn_blur", 0) else ""
    if a.sa:
        return f"{g}+SYN {arch} {rx}{lr} clean{st} 0%"
    if getattr(a, "recon_only", False):
        return f"{g} reconstruction only {arch} {rx}{lr}{' clean' if getattr(a, 'recon_clean', False) else ''}{aug}{st} 0%"
    return f"{g} {arch} {rx}{lr}{kinds}{aug}{st} {a.fraction:.0%}"


KRX_CHANNELS = 64          # --input-map auto: kernel RX (m = 2c) above this many channels (hyperspectral)
RECEPTIVE_FIELD = 32       # --context auto: the receptive field of the 3-level encoder in pixels (about 32-33)
CONTEXT_PYRAMID = 4        # --context on / auto: the input pyramid of the context switch (with --dilate); 3 until
                           # 29 Nov (the frozen model, receptive field about 200 px), 4 since (about 400 px)


def anomaly_sizes(Y: torch.Tensor, min_area: int = 10) -> list[int]:
    """The longest bounding-box side (pixels) of every connected anomaly region (8-connected, at least min_area
    pixels) in the masks Y (n, H, W)."""
    from scipy import ndimage as nd
    out = []
    for y in (Y > 0).numpy():
        if not y.any():
            continue
        lab, n = nd.label(y, structure=[[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        for i, sl in enumerate(nd.find_objects(lab), 1):
            if sl is not None and int((lab[sl] == i).sum()) >= min_area:
                out.append(max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
    return out


def decide_context(a, sets, mats) -> str:
    """--context auto: the input pyramid is on when the median longest side of the labeled anomaly
    regions exceeds the receptive field of the encoder. The masks come from the validation images (where the other
    settings are chosen too), else from the training images whose masks the model may use (a --seg-split, or every
    image with --fraction 1); never from the test images. Without masks the switch stays off. Returns a note."""
    sizes, src = [], ""
    for split in ("validation", "train"):
        for mat in mats:
            d = torch.load(Path(sets) / mat / f"{split}.pt", weights_only=False, mmap=True)
            Y = d["Y"]
            if split == "train":
                seg = d.get("seg", {})
                if getattr(a, "seg_split", None) is not None and a.seg_split in seg:
                    Y = Y[seg[a.seg_split].bool()]
                elif a.sa or a.fraction < 1.0:
                    Y = Y[:0]                            # not every training mask is known to the model
            sizes += anomaly_sizes(Y)
        if sizes:
            src = split
            break
    if not sizes:
        return "context auto: no anomaly masks, input pyramid off"
    med = float(torch.tensor(sizes, dtype=torch.float32).median())
    if med > RECEPTIVE_FIELD:
        a.pyramid, a.dilate = CONTEXT_PYRAMID, True
    return (f"context auto: median longest side {med:.0f} px of {len(sizes)} anomaly regions ({src} masks) "
            f"{'>' if med > RECEPTIVE_FIELD else '<='} {RECEPTIVE_FIELD} px: input pyramid "
            f"{'on' if med > RECEPTIVE_FIELD else 'off'}")


SMOOTH_MIN_WIDTH = 16.0         # --smooth-map auto: "large" = median region width >= half the receptive field (32 px)
SMOOTH_MIN_COMPACT = 0.3        # --smooth-map auto: "smooth boundary" = median 4 pi A / P^2 >= 0.3 (a disk: 1; a
                                # rectangle of aspect k: pi k / (k + 1)^2, 0.3 at about 8:1)
SMOOTH_MAX_BOUND = 16.0         # --smooth-map: the largest bound of the learned blur width (pixels)


def mask_shapes(Y: torch.Tensor, min_area: int = 10) -> tuple[list[float], list[float]]:
    """Width (diameter of the largest inscribed disk, pixels) and compactness 4 pi A / P^2 (skimage perimeter) of
    every connected anomaly region (8-connected, at least min_area pixels) in the masks Y (n, H, W)."""
    import numpy as np
    from scipy import ndimage as nd
    from skimage import measure
    W, Q = [], []
    for y in (Y > 0).numpy():
        if not y.any():
            continue
        lab = measure.label(y, connectivity=2)
        for r in measure.regionprops(lab):
            if r.area < min_area:
                continue
            c = np.pad(lab[r.slice] == r.label, 1)
            W.append(2.0 * float(nd.distance_transform_edt(c).max()))
            Q.append(4 * math.pi * r.area / max(r.perimeter, 1.0) ** 2)
    return W, Q


def decide_smooth(a, sets, mats) -> str:
    """--smooth-map: the learned blur of the score map (--learn-blur). off: none (the frozen model); on:
    sigma learned in (0, --learn-blur or 16) px; auto: learned only when the pixel masks the model trains with
    (the labeled training images: a --seg-split, or every image with --fraction 1; never validation or test masks)
    show large regions with smooth boundaries (median width >= SMOOTH_MIN_WIDTH and median compactness >=
    SMOOTH_MIN_COMPACT), and then with the bound min(16, median width / 4); without such masks (image labels only,
    simulated anomalies, no labels) it stays off. Sets a.learn_blur; returns a note."""
    mode = getattr(a, "smooth_map", "off")
    if mode == "off":
        if getattr(a, "learn_blur", 0) > 0:
            return f"smooth: --learn-blur {a.learn_blur:g} given, learned blur on"
        return ""
    if mode == "on":
        a.learn_blur = getattr(a, "learn_blur", 0) or SMOOTH_MAX_BOUND
        return f"smooth on: sigma learned in (0, {a.learn_blur:g}) px"
    Ws, Qs = [], []
    for mat in mats:
        d = torch.load(Path(sets) / mat / "train.pt", weights_only=False, mmap=True)
        Y, seg = d["Y"], d.get("seg", {})
        if a.sa or getattr(a, "recon_only", False):
            continue                                     # simulated anomalies or no labels: no real masks
        if getattr(a, "seg_split", None) is not None and a.seg_split in seg:
            Y = Y[seg[a.seg_split].bool()]
        elif a.fraction < 1.0:
            continue                                     # the labeled crops differ per seed: not known here
        w, q = mask_shapes(Y)
        Ws += w; Qs += q
    a.learn_blur = 0.0
    if not Ws:
        return "smooth auto: no pixel masks in the training labels, learned blur off"
    wm = float(torch.tensor(Ws).median()); qm = float(torch.tensor(Qs).median())
    on = wm >= SMOOTH_MIN_WIDTH and qm >= SMOOTH_MIN_COMPACT
    if on:
        a.learn_blur = min(SMOOTH_MAX_BOUND, wm / 4)
    return (f"smooth auto: {len(Ws)} masked regions, median width {wm:.1f} px (>= {SMOOTH_MIN_WIDTH:g}: "
            f"{wm >= SMOOTH_MIN_WIDTH}), median compactness {qm:.3f} (>= {SMOOTH_MIN_COMPACT:g}: "
            f"{qm >= SMOOTH_MIN_COMPACT}): learned blur " + (f"on, sigma in (0, {a.learn_blur:.1f}) px" if on else "off"))


def contaminate(Y: torch.Tensor, labeled: torch.Tensor | None, q: float, seed: int = 777) -> tuple[torch.Tensor, int]:
    """--contaminate q: a share q of the defective training images WITHOUT a pixel mask (all defective images when no
    split is given) is relabelled defect-free (mask and image label 0), as if they had slipped unnoticed into the
    defect-free pool: they enter the balanced batches as normal images and their pixels as normal pixels. The choice
    is fixed (its own generator), so every seed and arm sees the same images. Returns the masks and the count."""
    yimg = Y.flatten(1).bool().any(1)
    lab = torch.zeros_like(yimg) if labeled is None else labeled.bool()
    cand = (yimg & ~lab).nonzero()[:, 0]
    k = int(round(q * len(cand)))
    if k == 0:
        return Y, 0
    pick = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(seed))[:k]]
    Y = Y.clone()
    Y[pick] = 0
    return Y, k


def apply_pseudo(Y: torch.Tensor, labeled: torch.Tensor | None, path: str):
    """--pseudo FILE: {"index": (k,) training image indices, "masks": (k, H, W) bool}, for
    defective images without a mask. Each non-empty pseudo-mask replaces the image's mask and the image counts as
    labeled (its pixel loss applies); an empty one leaves the image as it was (image label only)."""
    d = torch.load(path, weights_only=False)
    idx, M = d["index"].long(), d["masks"].bool()
    if M.shape[1:] != Y.shape[1:]:
        raise SystemExit(f"--pseudo: masks {tuple(M.shape[1:])} do not match the images {tuple(Y.shape[1:])}")
    lab = torch.zeros(len(Y), dtype=torch.bool) if labeled is None else labeled.clone().bool()
    yimg = Y.flatten(1).bool().any(1)
    use = M.flatten(1).any(1) & yimg[idx] & ~lab[idx]
    Y = Y.clone()
    Y[idx[use]] = M[use].to(Y.dtype)
    lab[idx[use]] = True
    return Y, lab, int(use.sum())


def load_material(a, sets, mat):
    """The crops of one material: training (the clean crops for --sa), test, validation, shift validation."""
    d = {}
    if os.environ.get("GNRX_POOL_CPU") == "1":          # 8 Dec 2026 (16 GB laptop): the float16 values of the CPU pool,
        X, Y, K = TP.load_train(sets / mat)              # standardized in chunks: the same values as load_set followed
    else:                                                # by Pool(...).half(), without the float32 copy (5.8 GB, KSDD2)
        X, Y, K = load_set(sets / mat, "Train")
    d["test"], d["val"] = load_set(sets / mat, "Test"), load_set(sets / mat, "Validation")
    dt = torch.load(sets / mat / "train.pt", weights_only=False, mmap=True)
    d["stats"] = (dt["train_mean"].float(), dt["train_std"].float())
    if dt.get("valid_channel"):                          # padded images (make_ksdd2_sets.py): the last channel of X
        a.valid_channel = True                           # marks the real pixels
    if getattr(a, "seg_split", None) is not None:        # the official labeled images of split N (KolektorSDD2)
        if "seg" not in dt or a.seg_split not in dt["seg"]:
            raise SystemExit(f"--seg-split {a.seg_split}: the set {sets / mat} has no such split")
        a.labeled_mask = dt["seg"][a.seg_split].bool()
    if getattr(a, "pseudo", ""):                        # --pseudo FILE (30 Nov): ensemble pseudo-masks as labels
        Y, a.labeled_mask, a.pseudo_images = apply_pseudo(Y, getattr(a, "labeled_mask", None), a.pseudo)
    if getattr(a, "contaminate", 0) > 0:                # --contaminate q (30 Nov): defective images taken for clean
        Y, a.contaminated = contaminate(Y, getattr(a, "labeled_mask", None), a.contaminate)
    if a.shift_val:                                      # validation crops of this material in the base sets,
        ds = torch.load(Path(a.shift_val) / mat / "validation.pt", weights_only=False)   # standardized as here
        d["shift"] = ((ds["X"].float() - d["stats"][0].view(1, -1, 1, 1)) / d["stats"][1].view(1, -1, 1, 1),
                      ds["Y"], ds["K"])
    del dt
    if a.sa or getattr(a, "recon_clean", False):         # one-class setting: training crops without anomalies
        keep = Y.flatten(1).sum(1) == 0
        X, Y, K = X[keep], Y[keep], K[keep]
    if getattr(a, "recon_only", False):                  # all crops, and no label reaches the training
        Y = torch.zeros_like(Y)
    d["train"] = (X, Y, K)
    return d


def real_only(s: torch.Tensor, X: torch.Tensor, valid_channel: bool) -> torch.Tensor:
    """Score maps s (n, H, W) with the padded positions (valid channel of X below 0.5) set to NaN, which the metrics
    leave out (gnrx.evaluate drops non-finite scores). Unchanged without a valid-pixel channel."""
    if not valid_channel:
        return s
    return s.masked_fill(X[:, -1].reshape(s.shape) < 0.5, float("nan"))


IMAGE_KS = (1, 4, 16, 64, 256, 1024)   # the image scores read on the validation images (finish)


def image_ap(s: torch.Tensor, Y: torch.Tensor, k: int = 1) -> float:
    """Image-level average precision: the image score (mean of the k largest scores of each image's real positions;
    k = 1: the largest) against "has a defect"."""
    sm = image_score(torch.nan_to_num(s.flatten(1).float(), nan=float("-inf")), None, k)
    return auprc(sm, Y.flatten(1).any(1))


IMAGE_RULES = ("top", "top-median", "top-z")


def image_scores_rule(s: torch.Tensor, k: int, rule: str) -> torch.Tensor:
    """Image scores of the maps s (n, H, W; NaN outside the real pixels) by rule (22 Nov, validation only):
    top: the mean of the k largest scores (the paper's score); top-median: minus the image's median score (its
    background level); top-z: (top - mean) / std of the image's scores (how far the top stands out of its own image)."""
    z = s.flatten(1).float()
    top = image_score(torch.nan_to_num(z, nan=float("-inf")), None, k)
    if rule == "top":
        return top
    if rule == "top-median":
        return top - z.nanmedian(1).values
    if rule == "top-z":
        ok = ~torch.isnan(z)
        n = ok.sum(1).clamp(min=2)
        mu = torch.nan_to_num(z, nan=0.0).sum(1) / n
        var = (torch.nan_to_num(z - mu[:, None], nan=0.0) ** 2).sum(1) / (n - 1)
        return (top - mu) / var.sqrt().clamp(min=1e-6)
    raise ValueError(rule)


def image_ap_scores(sc: torch.Tensor, Y: torch.Tensor) -> float:
    """Image-level AP of given image scores sc (n,) against "has a defect"."""
    return auprc(sc.float(), Y.flatten(1).any(1))


@torch.no_grad()
def head_image_scores(net, X, device, k: int = 16, bs: int = 16) -> torch.Tensor:
    """--img-head: the image scores of GNRXNet.image_logit for the images X (n, c [+ 1], H, W)."""
    net.eval()
    return torch.cat([net.image_logit(X[i:i + bs].to(device), k).float().cpu() for i in range(0, len(X), bs)])


def finish(a, net, hist, t_train, mat, seed, name, d, device):
    """Scores, numerical checks and extra tests of one trained model; writes its result. With a valid-pixel channel
    (padded images), the metrics read the real pixels only, and the image-level AP is added."""
    (Xt, Yt, Kt), (Xv, Yv, Kv) = d["test"], d["val"]
    vc = bool(getattr(a, "valid_channel", False))
    t_score = time.time()
    s, t_inf = predict(net, Xt, device)
    sv = predict(net, Xv, device)[0]
    s_all, sv_all = s, sv                                # the full maps (smoothing reads the mirrored border too)
    s, sv = real_only(s, Xt, vc), real_only(sv, Xv, vc)
    ap_t, kinds_t, roc_t = pixel_metrics(s, Yt, Kt, device)    # one sort per score map, on the GPU when there is
    ap_v, kinds_v, _ = pixel_metrics(sv, Yv, Kv, device, roc=False)   # one (the numbers of auprc, per_kind, auroc)
    r = {"AUPRC": ap_t, "AUROC": roc_t, "per kind": kinds_t,
         "validation AUPRC": ap_v, "validation per kind": kinds_v,
         "parameters": net.n_parameters(), "steps": a.steps, "epochs": getattr(a, "epochs", 0) or None,
         "train seconds": t_train,
         "inference ms per crop": 1000 * t_inf, "a": float(torch.exp(net.m.a0).detach()),
         "t": float(net.m.t.detach()), "model": a.model, "rx": a.rx, "trim": a.trim,
         "em steps": a.em_steps if a.rx == "em" else 0, "ridge": a.ridge_mode, "lam_r": a.lam_r if a.model in ON_Z else 0.0,
         "L_R every 500 steps": hist, "device": str(device), "torch": torch.__version__}
    if getattr(a, "contaminated", 0):
        r["contaminated images"] = a.contaminated
    if getattr(a, "pseudo_images", 0):
        r["pseudo-labelled images"] = a.pseudo_images
    if vc:
        k = img_topk(a)                                  # the configuration's own image score (headline)
        r["image AP"], r["validation image AP"] = image_ap(s, Yt, k), image_ap(sv, Yv, k)
        r["image top-k"] = k
        for kk, nm in ((1, "max"), (16, "top16")):       # both scores for every configuration (comparable rows)
            r[f"image AP {nm}"], r[f"validation image AP {nm}"] = image_ap(s, Yt, kk), image_ap(sv, Yv, kk)
        # the image score read with other k (inference only; training keeps its own k): validation, for the choice
        r["validation image AP by k"] = {str(kk): image_ap(sv, Yv, kk) for kk in IMAGE_KS}
        r["validation image AP by rule"] = {f"{ru} k{kk}": image_ap_scores(image_scores_rule(sv, kk, ru), Yv)
                                            for ru in IMAGE_RULES for kk in (16, 256)}     # 22 Nov, validation only
        r["image AP by k"] = {str(kk): image_ap(s, Yt, kk) for kk in IMAGE_KS}      # the test split: final runs
        if getattr(net, "img_head", False):              # --img-head: the learned image score is the headline
            r["image AP"] = image_ap_scores(head_image_scores(net, Xt, device, k), Yt)
            r["validation image AP"] = image_ap_scores(head_image_scores(net, Xv, device, k), Yv)
            r["image score"] = "img-head"
    for sg in getattr(a, "smooth", []) or []:            # the same scores after a Gaussian blur of the logit map
        st_, sv_ = (real_only(smooth_maps(s_all, sg), Xt, vc), real_only(smooth_maps(sv_all, sg), Xv, vc))
        ap_, _, roc_ = pixel_metrics(st_, Yt, None, device)
        r.setdefault("smooth", {})[f"{sg:g}"] = {"AUPRC": ap_, "AUROC": roc_,
                                                  "validation AUPRC": pixel_metrics(sv_, Yv, None, device, roc=False)[0]}
    if a.pack and a.steps > 0:
        r["packed"] = a.pack
    if getattr(net, "init_info", None):
        r["init"] = net.init_info
    if getattr(a, "distill", ""):
        r["distill"] = {"targets": a.distill.format(mat=mat), "lam_kd": a.lam_kd}
    if getattr(net, "refine", "") and getattr(net.m.refine, "blur_max", 0) > 0:
        r["learned blur sigma"] = float(net.m.refine.sigma().detach())
    if a.steps > 0 and hasattr(net, "area_rho"):         # the area hinge: its threshold and how often it acted
        r["area rho"] = net.area_rho
        r["area hinge active share"] = {"all steps": net.area_hinge_share[0], "last fifth": net.area_hinge_share[1]}
    if a.model in ON_Z:
        r.update({"ridge value": a.ridge, "head mode": a.head_mode, "head std": a.head_std, "a max": a.a_max,
                  "head bound": getattr(a, "head_bound", 0.0),
                  "backbone": getattr(a, "backbone", "") or "none", "backbone dim": getattr(a, "bb_dim", 16),
                  "backbone stage": getattr(a, "bb_stage", 3),
                  "backbone frozen parameters": (bb_frozen_params(a.backbone, getattr(a, "bb_stage", 3))
                                                 if (getattr(a, "backbone", "") or "none") != "none" else 0),
                  "d": a.d, "head lr": a.head_lr or a.lr, "act": a.act, "sin per level": a.sin_per_level, "gate": a.gate,
                  "crop": a.crop})
        if a.model == "gnrx":
            r["head bias"] = float(net.m.head.bias.detach())
    if "shift" in d:
        Xs, Ys, Ks = d["shift"]
        ss = predict(net, Xs, device)[0]
        r["shift validation AUPRC"], r["shift validation per kind"], _ = pixel_metrics(ss, Ys, Ks, device, roc=False)
    t_checks = time.time()
    if not a.no_checks and a.model != "base":
        r["numeric"] = numeric_checks(net, Xt, Yt, device, steps=a.steps)
    t_extra = time.time()
    for spec in a.extra_test if a.model != "base" else []:
        nm, tmpl = spec.split("=", 1)
        r.setdefault("extra tests", {})[nm] = extra_test(net, tmpl.format(mat=mat), *d["stats"], device)
        w0 = net.window
        for w in getattr(a, "extra_windows", []):        # the same model with RX windows of side w
            net.window = w
            r["extra tests"][f"{nm} win{w}"] = extra_test(net, tmpl.format(mat=mat), *d["stats"], device)
        net.window = w0
    r["score seconds"] = {"scores": round(t_checks - t_score, 2), "numerical checks": round(t_extra - t_checks, 2),
                          "extra tests": round(time.time() - t_extra, 2)}
    drop_graphs(net)                                     # the graphs of this model are not needed any more
    path = Path(a.out) / mat / f"results_s{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.save_weights:                                   # the trained model, for figures and later tests
        from gnrx.weights import weight_path
        wp = weight_path(a.out, mat, name, seed)
        wp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "gnrx", "name": name, "material": mat, "seed": seed, "channels": int(Xt.shape[1]),
                    "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, list))},
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}}, wp)
    write_result(path, name, r, float(Yt.float().mean()))
    if vc:                                               # KolektorSDD2 (padded sets): the log shows validation only;
        shown = f"validation AUPRC {r['validation AUPRC']:.3f}"   # the test split is read once, in the final runs
    else:
        shown = f"AUPRC {r['AUPRC']:.3f}"
    print(f"{mat} s{seed} {name}: {shown} ({t_train:.0f} s, {r['parameters']} params)", flush=True)


def load_weights(path, device="cpu"):
    """A model stored by --save-weights (eval mode)."""
    b = torch.load(path, weights_only=False, map_location="cpu")
    net = build(b["channels"], argparse.Namespace(**b["args"]), b["seed"])
    net.load_state_dict(b["state"])
    return net.to(device).eval()


class Ensemble(torch.nn.Module):
    """GN-RX with M models (26 Nov 2026): the mean of the logit maps of M independently trained seeds, M x 19,168
    parameters; M = 1 is the single model (the default everywhere). A size the user chooses, like the width of a
    network: nothing is tuned. With M > 1 the models run as one packed network (gnrx.packed: every convolution one
    grouped convolution, one pass for all M), which gives the same maps as M separate calls."""

    def __init__(self, nets: list, packed: bool = True):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)
        self.M, self.model = len(nets), nets[0].model
        self._packed = None
        if packed and self.M > 1:
            from gnrx.packed import Packed
            self._packed = Packed(list(nets))

    def parameter_count(self) -> int:
        """Parameters used at inference (GNRXNet.n_parameters: 19,168 for RGB per model), M times."""
        return sum(n.n_parameters() for n in self.nets)

    @torch.no_grad()
    def forward(self, x):
        if self.M == 1:
            return self.nets[0](x)
        if self._packed is not None:
            return self._packed.call("forward", x.unsqueeze(0).expand(self.M, *x.shape)).mean(0)
        return torch.stack([n(x) for n in self.nets]).mean(0)

    @torch.no_grad()
    def infer(self, x):
        return self.nets[0].infer(x) if self.M == 1 else self(x)


def load_ensemble(paths: list, device="cpu", packed: bool = True) -> Ensemble:
    """GN-RX with M = len(paths) models stored by --save-weights (train them with --seeds 0 .. M-1)."""
    return Ensemble([load_weights(p, device) for p in paths], packed).eval()


def epoch_images(a, X: torch.Tensor, Y: torch.Tensor) -> int:
    """Training images in one epoch (--epochs): all of them, or with --mixed twice the images with a defect (the
    balanced epoch of Bozic et al. 2021 and SuperSimpleNet: each defect image once and as many without a defect)."""
    if getattr(a, "mixed", False):
        return 2 * int(Y.flatten(1).bool().any(1).sum())
    return len(X)


def with_epochs(a, X: torch.Tensor, Y: torch.Tensor):
    """The options with --steps set from --epochs for this training set (a itself without --epochs)."""
    if not getattr(a, "epochs", 0):
        return a
    b = copy.copy(a)
    b.steps = max(1, round(a.epochs * epoch_images(a, X, Y) / a.batch))
    return b


def run(a, tasks, name, sets):
    device = a.device
    bank = None
    by_mat = {}
    for mat, seed in tasks:
        by_mat.setdefault(mat, []).append(seed)
    for mat, seeds in by_mat.items():
        d = load_material(a, sets, mat)
        X, Y, K = d["train"]
        if a.sa and bank is None:
            bank = TP.make_bank(a.dtd, a.crop or int(X.shape[-1]))
        a_mat = a
        a = with_epochs(a_mat, X, Y)                     # --epochs: the steps of this material
        for seed in seeds:
            path = Path(a.out) / mat / f"results_s{seed}.json"
            if path.exists() and name in json.loads(path.read_text()):
                continue
            t0 = time.time()
            if a.steps == 0:
                torch.manual_seed(seed)
                net, hist = build(d["test"][0].shape[1], a, seed).to(device).eval(), []
            else:
                net, hist = train(X, Y, a.fraction, seed, a, device, K, bank if a.sa else None,
                                  d["stats"] if a.sa else None)
            finish(a, net, hist, time.time() - t0, mat, seed, name, d, device)
        a = a_mat


def run_packed(a, tasks, name, sets):
    """--pack G: the models in packs of G (all materials of a pack in one pool), then each model is scored."""
    device = a.device
    D = {mat: load_material(a, sets, mat) for mat in dict.fromkeys(m for m, _ in tasks)}
    X0 = next(iter(D.values()))["train"][0]
    bank = TP.make_bank(a.dtd, a.crop or int(X0.shape[-1])) if a.sa else None
    if getattr(a, "mixed_sa", 0) > 0 or (getattr(a, "mixed", False) and getattr(a, "label_sa", 0) > 0):
        # --mixed-sa, or --label-sa with --mixed: a bank of the size of the longer image side
        a.msa_bank = TP.make_bank(a.dtd, int(max(X0.shape[-2:])))
    if getattr(a, "label_sa", 0) > 0 and not getattr(a, "mixed", False):   # --label-sa on labeled crops
        a.lsa_bank = TP.make_bank(a.dtd, a.crop or int(X0.shape[-1]))
    groups = {}                                          # --epochs: a pack holds models with the same steps
    for t in tasks:
        groups.setdefault(with_epochs(a, *D[t[0]]["train"][:2]).steps, []).append(t)
    packs = [(st, g[i:i + a.pack]) for st, g in groups.items() for i in range(0, len(g), a.pack)]
    a_all = a
    for st, specs in packs:
        a = copy.copy(a_all)
        a.steps = st
        t0 = time.time()
        nets, hists = train_pack({m: D[m]["train"] for m, _ in specs}, specs, a, device, bank,
                                 {m: D[m]["stats"] for m, _ in specs}
                                 if a.sa or getattr(a, "mixed_sa", 0) > 0 or getattr(a, "label_sa", 0) > 0 else None)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        t_train = (time.time() - t0) / len(specs)
        print(f"pack of {len(specs)} models: {time.time() - t0:.0f} s ({t_train:.1f} s per model)", flush=True)
        for (mat, seed), net, hist in zip(specs, nets, hists):
            finish(a, net, hist, t_train, mat, seed, name, D[mat], device)


PRESETS = {"--final": ["--d", "4", "--trim", "0.9", "--head-mode", "center"],      # the defaults
           "--frozen": ["--d", "4", "--trim", "0.9", "--head-mode", "center",     # the frozen model (19 Nov):
                        "--refine", "headg", "--img-topk", "256"],              # gated refinement, top-256 image loss
           "--draft": ["--d", "8", "--trim", "0.95", "--head-mode", "linear",      # the model of the 12 Nov. draft
                       "--context", "off", "--input-map", "rx"]}                   # (no automatic switches)


def expand_presets(argv: list[str]) -> list[str]:
    """--final, --frozen and --draft stand for their options at their place in the command line, so an option given after
    them wins (--draft first, then the options of a configuration)."""
    out = []
    for x in argv:
        out += [x] + PRESETS[x] if x in PRESETS else [x]
    return out


def build_parser(sets_required: bool = True) -> argparse.ArgumentParser:
    """The options of this script (also used by scripts/hsi_gnrx_train.py, which needs no --sets / --out)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", required=sets_required)
    ap.add_argument("--out", required=sets_required)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--fraction", type=float, default=0.0)
    ap.add_argument("--model", choices=["gnrx", "nohead", "head", "base", "grxh", "grx"], default="gnrx",
                    help="gnrx: GN-RX (the main model); nohead: without the head; head: RX on the input + head; base: "
                         "that model with plain RX computed by this script's training loop, for the parity test "
                         "against train_packed; grxh, grx: the earlier names of gnrx, nohead")
    ap.add_argument("--rx", choices=["plain", "robust", "em"], default="em")
    ap.add_argument("--trim", type=float, default=0.9,
                    help="share of the positions kept in the second pass of the robust background (0.9: the 10%% largest distances are trimmed, the default for every data set). Keep the trimmed share above the expected anomaly share of an image. Larger anomalies are left to the EM step")
    ap.add_argument("--em-steps", type=int, default=1)
    ap.add_argument("--ridge-mode", choices=["joint", "block"], default="joint",
                    help="gnrx, nohead: one ridge for z (the default), or one for the input and one for "
                         "the features")
    ap.add_argument("--lam-r", type=float, default=0.1, help="weight of the masked reconstruction (gnrx, nohead); "
                                                             "0: no reconstruction and no decoder")
    ap.add_argument("--ridge", type=float, default=RIDGE, help="gnrx, nohead: ridge of z, times the mean variance")
    ap.add_argument("--head-mode", choices=["linear", "add", "center", "white", "addc"], default=None,
                    help="add: softplus(head) - log 2, the head can only add to the RX score; center: head(f - mu_f) "
                         "with the background mean of the image; white: the head on the whitened feature coordinates; "
                         "addc: center and add")
    ap.add_argument("--head-lr", type=float, default=0.0, help="learning rate of the head (0: --lr)")
    ap.add_argument("--head-std", type=float, default=0.0, help="gnrx: std of the random start of the head weights")
    ap.add_argument("--a-max", type=float, default=0.0, help="upper bound of the slope a (0: none)")
    ap.add_argument("--act", choices=["gelu", "mix", "relu", "silu"], default="gelu",
                    help="activation of the encoder: mix = half of the channels of every layer use sin instead of GELU; "
                         "relu, silu: instead of GELU (faster on a CPU)")
    ap.add_argument("--crop", type=int, default=0, help="train on random crops of this side (0: whole images)")
    ap.add_argument("--crop-rows", type=int, default=0,
                    help="packed training on windows of this many whole rows (e.g. 648 of KolektorSDD's 1288: two "
                         "windows cover an image); validation and test on whole images. With --mixed: pixel-labelled "
                         "defects inside the window (--crop-defect, default 1), a window's image label from its mask, "
                         "and for a defective image with an image label only the half chosen by --crop-pick")
    ap.add_argument("--crop-pick", choices=["score", "random"], default="score",
                    help="--crop-rows with --mixed: the half (rows 0..R or H-R..H) of a defective image without a "
                         "mask: the one with the higher image score of the current model (no gradient), or random")
    ap.add_argument("--gate", type=float, default=0.0,
                    help="contrast gate: features times v / (v + gate^2), v = variance of the input image (0: off)")
    ap.add_argument("--final", action="store_true",
                    help="the final model (the default since 2026-11-14): --d 4 --trim 0.9 --head-mode center")
    ap.add_argument("--draft", action="store_true",
                    help="the draft model of 2026-11-12: --d 8 --trim 0.95 --head-mode linear (options after it win)")
    ap.add_argument("--frozen", action="store_true",
                    help="the frozen model of 2026-11-19: --final --refine headg --img-topk 256 (set --epochs: 160 on "
                         "the synthetic crops, 200 balanced epochs with --mixed, 420 on the MVTec AD textures)")
    ap.add_argument("--rx-window", type=int, default=0,
                    help="images larger than this: RX statistics and the centered head per window of this side (0: one "
                         "global RX per image). The features still come from the whole image")
    ap.add_argument("--extra-windows", type=int, nargs="*", default=[],
                    help="score every extra test also with these RX windows (--rx-window), the same trained model")
    ap.add_argument("--sin-per-level", type=int, default=0,
                    help="this many of the --d feature channels of every level pass through sin")
    ap.add_argument("--shift-val", default="", help="base sets: also score <base>/<material>/validation.pt")
    ap.add_argument("--extra-test", nargs="*", default=[], metavar="NAME=FILE",
                    help="also score the test images of these files ({mat}: the material), any image size")
    ap.add_argument("--no-checks", action="store_true", help="skip the numerical checks")
    ap.add_argument("--pack", type=int, default=int(os.environ.get("GNRX_PACK", "0")),
                    help="train this many models in one pass on the device (0: one model per process; default: the "
                         "environment variable GNRX_PACK). The same models up to rounding, far faster on a GPU")
    ap.add_argument("--save-weights", action="store_true", help="store every trained model under <out>/<material>/weights")
    ap.add_argument("--init", default="",
                    help="warm start (25 Nov): the weights of a model stored by --save-weights as the start of "
                         "training ({seed}: the seed of the model); parameters only, the reference statistics start "
                         "anew; an RGB model starting a gray one gets the sum of its first-layer weights over R, G, B")
    ap.add_argument("--distill", default="",
                    help="distillation (25 Nov): soft pixel targets of a teacher ensemble ("
                         "{mat}: the material), in the order of the training images; packed training with --mixed "
                         "and whole images only. Adds --lam-kd x the BCE to the targets on every training image")
    ap.add_argument("--lam-kd", type=float, default=1.0, help="weight of the --distill loss")
    ap.add_argument("--smooth-map", choices=["off", "on", "auto"], default="off",
                    help="learned smoothing switch (25 Nov): off (the frozen model), on (--learn-blur bound, default "
                         "16 px), auto: on only when the training pixel masks show large regions (median width >= 16 "
                         "px) with smooth boundaries (median 4 pi A / P^2 >= 0.3), bound median width / 4")
    ap.add_argument("--learn-blur", type=float, default=0.0,
                    help="learned smoothing (25 Nov): a Gaussian blur of the final logit map with a learned width "
                         "sigma = B x sigmoid(u) in (0, B) pixels, B the given bound (0: off), one parameter, start 0.5 "
                         "px; trained with the other scalars; sigma near 0 means no smoothing")
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--ratio", type=float, default=0.6)
    ap.add_argument("--sa", action="store_true", help="0%% labels: simulated anomalies on clean crops (DTD, --dtd)")
    ap.add_argument("--recon-only", action="store_true",
                    help="0%% labels, no simulated anomalies: the masked reconstruction alone trains the encoder. All "
                         "training crops are used, their labels are set to zero and the detection loss has weight 0, "
                         "so the head, the refinement and the scalars keep their start values; --context auto is off")
    ap.add_argument("--recon-clean", action="store_true",
                    help="with --recon-only: the training crops without anomalies only (the one-class setting of --sa)")
    ap.add_argument("--dtd", default="../Data/External/DTD")
    ap.add_argument("--seen-kinds", nargs="*", type=int, default=[], help="labels of these anomaly kinds only")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="training length in epochs (replaces --steps when > 0): one epoch is one pass "
                         "over the training images, with --mixed the balanced epoch of Bozic et al. and SuperSimpleNet "
                         "(every training image with a defect and as many without). Steps = round(epochs x images per "
                         "epoch / batch), per material")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--levels", type=int, default=3, help="encoder levels (the final model: 3)")
    ap.add_argument("--rff", type=int, default=0, help="m fixed random Fourier features of the input in the RX "
                    "(z = [x; phi(x); f]); 0: none (the final model)")
    ap.add_argument("--rff-map", type=int, default=0,
                    help="the input map of the RX: m <= c channels (default 0): z = [x; f]; m > c: "
                         "z = [orf(x); f] with m fixed orthogonal random features of the input (kernel RX inside "
                         "GN-RX; no parameters). Suggested: 0 for RGB-like inputs, 2c for hyperspectral inputs (4c for small "
                         "images or ample GPU memory)")
    ap.add_argument("--rff-only", action="store_true",
                    help="with --rff m: z = [phi(x); f], the input itself leaves the RX (the untrained model is then "
                         "random-feature kernel RX with the robust background; for spectral inputs)")
    ap.add_argument("--rff-scale", type=float, default=1.0, help="RFF bandwidth: this x the RMS pairwise distance")
    ap.add_argument("--rff-kind", choices=["rff", "orf"], default="rff",
                    help="random Fourier features (Gaussian directions) or orthogonal random features")
    ap.add_argument("--rff-rank", type=int, default=0,
                    help="> 0: project phi on its r leading principal directions per image (low-rank RX)")
    ap.add_argument("--block", choices=["plain", "ds"], default="plain",
                    help="encoder convolutions: plain 3 x 3 (the final model) or depthwise-separable")
    ap.add_argument("--crop-defect", type=float, default=0.0,
                    help="with --crop: probability that the window of a labeled crop with a defect is placed on the "
                         "defect rows (KolektorSDD2, few labeled defects); 0: uniform windows")
    ap.add_argument("--seg-split", type=int, default=None, choices=[0, 5, 10, 15, 16, 20, 33, 53, 126, 246],
                    help="KolektorSDD2: the labeled images of the official split N (all images without defects and N "
                         "with defects; the other defective images stay unlabeled); --fraction is then ignored")
    ap.add_argument("--mixed", action="store_true",
                    help="mixed supervision (KolektorSDD2): image labels for all training images, pixel labels for "
                         "the labeled ones and the images without defects; an image loss (BCE on the mean of the "
                         "top-k logits) and balanced batches (half with a defect); whole images (no --crop)")
    ap.add_argument("--lam-img", type=float, default=1.0, help="weight of the image loss of --mixed")
    ap.add_argument("--mixed-sa", type=float, default=0.0,
                    help="--mixed (packed training): each image without a defect gets a simulated anomaly (the DRAEM "
                         "recipe of --sa, DTD textures) with this probability; its mask is its pixel target and its "
                         "image label becomes 1, as SuperSimpleNet does on top of the real labels")
    ap.add_argument("--label-sa", type=float, default=0.0,
                    help="labels (--fraction > 0 or --mixed, packed training): each labeled crop or image of a batch gets "
                         "a simulated anomaly (the DRAEM recipe of --sa) with this probability; its target is the union "
                         "of the real mask and the simulated one, so the labels stay exact; with --mixed every image "
                         "with pixel labels qualifies and its image label becomes 1 (22-23 Nov)")
    ap.add_argument("--backbone", choices=["none", "effb0"], default="none",
                    help="side study (21 Nov), RGB only: frozen ImageNet EfficientNet-B0 up to --bb-stage (3: 65,730 "
                         "frozen parameters, 1/4 and 1/8 outputs), projected to --bb-dim channels that join the "
                         "learned features (the RX, the head and the refinement read them)")
    ap.add_argument("--bb-dim", type=int, default=16, help="channels of the frozen features after the projection")
    ap.add_argument("--bb-stage", type=int, default=3, help="last EfficientNet-B0 stage used (3: 1/8, 4: 1/16)")
    ap.add_argument("--head-bound", type=float, default=0.0,
                    help="kappa > 0: the head term and the refinement residual become kappa tanh(./kappa) (21 Nov; "
                         "0: unbounded, the frozen model)")
    ap.add_argument("--refine-hidden", type=int, default=4,
                    help="hidden channels of the refinement head (head, head0, headg; 4: 509 parameters with headg)")
    ap.add_argument("--img-topk", type=int, default=0,
                    help="positions in the image score (training with --mixed, image AP); 0: 16 with --mixed, else 1")
    ap.add_argument("--refine", choices=list(Refine.KINDS), default="none",
                    help="learned refinement of the logit map after the RX (starts as the identity): blur (learned "
                         "mix of Gaussian blurs, 2 parameters), conv (3 x 3 convolutions on the probability map, 153), "
                         "head (3 x 3 convolutions on the probability map and the features, 509 at df = 12), head0 "
                         "(the safe head: centred inputs, no bias; a constant image is left unchanged; 504)")
    ap.add_argument("--smooth", nargs="*", type=float, default=[],
                    help="also score after a Gaussian blur of the logit map with these sigmas (pixels): result key "
                         "'smooth' -> {sigma: AUPRC, AUROC, validation AUPRC}; inference only")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam-tv", type=float, default=0.01)
    ap.add_argument("--lam-area", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.10, help="area hinge threshold (--rho-rule fixed)")
    ap.add_argument("--rho-rule", choices=["fixed", "data"], default="fixed",
                    help="data: the largest anomaly share of the pixel-labelled training inputs (as the model sees "
                         "them; simulated masks with --sa) plus --rho-margin")
    ap.add_argument("--rho-margin", type=float, default=0.02)
    ap.add_argument("--trim-fence", type=float, default=0.0,
                    help="(30 Nov) k > 0: the trimmed share of each image from its own distances, the positions above "
                         "Q3 + k IQR of the log distances of the first pass, at least 0.5%% and at most 20%% "
                         "(replaces --trim)")
    ap.add_argument("--sa-krx", type=float, default=0.0,
                    help="(30 Nov, with --sa) the share q of each image that an untrained kernel RX scores highest "
                         "is not allowed for a simulated anomaly (krx_allowed)")
    ap.add_argument("--sa-self", type=float, default=0.0,
                    help="(30 Nov, with --sa) with this probability the anomaly texture is a shifted and rotated copy "
                         "of the image itself (structural anomalies) instead of a DTD texture")
    ap.add_argument("--pseudo", default="",
                    help="(30 Nov) pseudo-masks for the defective training images without a mask: "
                         "they become pixel labels (self-training from an ensemble)")
    ap.add_argument("--contaminate", type=float, default=0.0,
                    help="(30 Nov, robustness study) relabel this share of the defective training images without a "
                         "mask as defect-free (fixed choice, the same for every seed); validation and test unchanged")
    ap.add_argument("--bg2", action="store_true",
                    help="(30 Nov, screen 5) the last background pass as a mixture of two Gaussians (two EM "
                         "iterations, responsibility-weighted distance); no parameters; uses the reference RX path")
    ap.add_argument("--sa-img", type=float, default=0.0,
                    help="with --sa and --pack (30 Nov, screen 2): every image of the batch enters the detection loss "
                         "(half with a simulated anomaly, half clean) and an image loss (BCE on the mean of the "
                         "--img-topk largest logits, label = simulated mask not empty) with this weight")
    # training options (2026-11-16; packed training only; all off by default)
    ap.add_argument("--swa", type=float, default=0.0,
                    help="stochastic weight averaging: the trained model is the uniform mean of the weights after each "
                         "step of the last share f of the training (e.g. 0.25; 0: off; packed training)")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="exponential moving average of the weights with this decay (e.g. 0.999); the averaged "
                         "weights are the trained model (warm-up: decay min(ema, (1 + step) / (10 + step)))")
    ap.add_argument("--lr-sched", choices=["const", "cosine"], default="const",
                    help="cosine: every learning rate follows 0.05 + 0.95 (1 + cos(pi step / steps)) / 2 of its value")
    ap.add_argument("--feat-noise", type=float, default=0.0,
                    help="anomalies in feature space (after SimpleNet / SuperSimpleNet): Gaussian noise, this x the "
                         "per-image std of each feature channel, added to f inside a DRAEM mask, labelled anomalous; "
                         "on images without a pixel anomaly label (all images with --sa), each with --feat-noise-p")
    ap.add_argument("--feat-noise-p", type=float, default=0.5)
    ap.add_argument("--mask-dilate", type=int, default=0,
                    help="dilate the training pixel labels with a square of this side (odd; Bozic et al.: 15)")
    ap.add_argument("--dist-weight", type=float, default=0.0,
                    help="p > 0: the BCE of anomalous training pixels weighted by m (d / d_max)^p, d the distance to "
                         "the nearest normal pixel, normalized per connected region (Bozic et al., KSDD2: p = 2, m = 3); "
                         "normal pixels 1")
    ap.add_argument("--dist-max", type=float, default=1.0, help="m of --dist-weight")
    # architecture options (2026-11-16; all off by default)
    ap.add_argument("--flatten", type=float, default=0.0,
                    help="subtract the large-scale shading of the input, a Gaussian low-pass of this sigma in pixels "
                         "(e.g. 64; 0: off, the frozen model), in training and at inference")
    ap.add_argument("--trim-nbhd", type=int, default=0,
                    help="rank the positions for the trimming by their mean distance over a k x k neighborhood "
                         "(odd k, e.g. 3; 0: off, the frozen model): the same trimmed share, but an anomaly and its "
                         "border go first")
    ap.add_argument("--em-all", action="store_true",
                    help="the EM step weights every position by 1 - P (the trimmed ones too), so the trim shapes only "
                         "the first estimate of the background")
    ap.add_argument("--pyramid", type=int, default=1,
                    help="S > 1: the encoder also reads the input averaged over 2^k x 2^k blocks, k < S; features of "
                         "all scales resized and summed (shared weights, no extra parameters). The context switch "
                         "(--pyramid 4 --dilate) needs images of at least 89 pixels per side (--pyramid 3: 45)")
    ap.add_argument("--dilate", action="store_true", help="dilation 2 in the last encoder level (no extra parameters)")
    ap.add_argument("--context", choices=["auto", "off", "on"], default="auto",
                    help="the context switch: on = --pyramid 4 --dilate (3 before 29 Nov); auto (default) = on when the "
                         "median longest side of the labeled anomaly regions (validation masks, else the labeled "
                         "training masks) exceeds the receptive field (32 px), off without masks; --pyramid / "
                         "--dilate given explicitly win. --draft sets off")
    ap.add_argument("--input-map", choices=["auto", "rx", "krx"], default="auto",
                    help="the RX mode switch: rx = z = [x; f]; krx = z = [orf(x); f] with m = 2c (or "
                         "--rff-map m); auto (default) = krx for more than 64 channels (hyperspectral), else rx. "
                         "--rff-map / --rff given explicitly win. --draft sets rx")
    ap.add_argument("--img-head", action="store_true",
                    help="--mixed: a learned image score from the pooled logits and features (ImageHead, 28 parameters "
                         "at df = 12) added to the top-k mean; the image AP then uses it")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("GNRX_WORKERS") or os.environ.get("GRX_WORKERS", "1")),
                    help="processes that share the device (default: the environment variable GNRX_WORKERS, or 1)")
    ap.add_argument("--shard", default="", help="internal: k/n, this process trains every n-th model from k")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def finish_args(a):
    """The settings that follow from the parsed options (head mode, model alias, device from the environment)."""
    if a.head_mode is None:                              # the centered head is a GN-RX option; the other models
        a.head_mode = "center" if ALIASES.get(a.model, a.model) == "gnrx" else "linear"     # keep their linear head
    a.model = ALIASES.get(a.model, a.model)
    dev = os.environ.get("GNRX_DEVICE") or os.environ.get("GRX_DEVICE")
    if dev:                                              # e.g. cpu: many CPU processes instead of a shared GPU
        a.device = dev
    return a


def main():
    a = finish_args(build_parser().parse_args(expand_presets(sys.argv[1:])))
    if a.model == "base" and (a.steps == 0 or a.rx != "plain"):
        a.rx = "plain"
    if a.sa and (a.fraction > 0 or a.model not in ON_Z):
        raise SystemExit("--sa is the zero-label setting of the models gnrx and nohead")
    if getattr(a, "recon_clean", False) and not getattr(a, "recon_only", False):
        raise SystemExit("--recon-clean needs --recon-only")
    if getattr(a, "recon_only", False):                  # the reconstruction alone (23 Nov): no label is read
        if a.sa or a.fraction > 0 or a.model not in ON_Z or a.lam_r <= 0 or getattr(a, "mixed", False) \
                or getattr(a, "seg_split", None) is not None or a.seen_kinds or getattr(a, "label_sa", 0) > 0:
            raise SystemExit("--recon-only: models gnrx and nohead with --lam-r > 0, without --fraction, --sa, "
                             "--mixed, --seg-split, --seen-kinds, --label-sa")
        a.fraction = 1.0                                 # every crop goes through the detection pass, with weight 0
        if a.context == "auto":                          # no masks are read, so the switch is off unless given
            a.context = "off"
    if getattr(a, "seg_split", None) is not None:        # the labeled images come from the set (--fraction unused)
        if a.sa:
            raise SystemExit("--seg-split and --sa exclude each other")
        a.fraction = 1.0
    if getattr(a, "mixed", False) and (a.sa or getattr(a, "crop", 0)):
        raise SystemExit("--mixed: whole images with image labels (no --crop, no --sa; windows: --crop-rows)")
    if getattr(a, "crop_rows", 0):
        if not a.pack:
            raise SystemExit("--crop-rows: packed training only (--pack)")
        if getattr(a, "crop", 0) or a.sa or getattr(a, "rho_rule", "fixed") == "data":
            raise SystemExit("--crop-rows: not with --crop, --sa or --rho-rule data")
    if a.steps > 0 and not a.sa and a.fraction <= 0:
        raise SystemExit("give --fraction > 0, --sa, or --steps 0")
    TP.ARCH.update(width=a.width, d=a.d)
    sets = Path(a.sets)
    mats = [m for m in MATERIALS if (sets / m / "train.pt").exists()] if a.materials == ["all"] else a.materials
    if a.context == "on" or (a.context == "auto" and getattr(a, "pyramid", 1) <= 1 and not a.dilate):
        if a.context == "on":
            a.pyramid, a.dilate = CONTEXT_PYRAMID, True
        elif not a.shard:
            print(decide_context(a, sets, mats), flush=True)
        else:
            decide_context(a, sets, mats)                # a worker decides the same way (no second message)
    note = decide_smooth(a, sets, mats)                  # --smooth-map: sets a.learn_blur (before the result name)
    if note and not a.shard:
        print(note, flush=True)
    name = result_name(a)
    todo = []
    for seed in a.seeds:
        for mat in mats:
            path = Path(a.out) / mat / f"results_s{seed}.json"
            if not (path.exists() and name in json.loads(path.read_text())):
                todo.append((mat, seed))
    if a.pack and a.steps > 0 and a.model != "base":      # packs on the device: no worker processes
        print(f"{name}: {len(todo)} models to train in packs of {a.pack}", flush=True)
        if a.threads:
            torch.set_num_threads(a.threads)
        from gnrx.gpu import limit_gpu_memory
        limit_gpu_memory(a.device)
        if torch.device(a.device).type == "cuda":
            torch.backends.cudnn.benchmark = os.environ.get("GNRX_DETERMINISTIC") != "1"
            torch.backends.cuda.preferred_linalg_library("cusolver")
        if todo:
            run_packed(a, todo, name, sets)
        return
    if not a.shard:
        print(f"{name}: {len(todo)} models to train", flush=True)
        if a.workers > 1 and todo:                       # the same call in N processes, each with its share
            n = min(a.workers, len(todo))
            env = dict(os.environ, GNRX_TASKS=json.dumps(todo))       # every worker gets the same list
            procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--shard",
                                       f"{k}/{n}"], env=env) for k in range(n)]
            rc = [p.wait() for p in procs]
            if any(rc):
                raise SystemExit(f"{sum(r != 0 for r in rc)} of {n} worker processes failed (exit codes {rc})")
            return
    else:                                                # a worker: the list is the same in every worker
        k, n = map(int, a.shard.split("/"))
        todo = [tuple(t) for t in json.loads(os.environ["GNRX_TASKS"])][k::n]
    if a.threads:
        torch.set_num_threads(a.threads)
    elif a.shard:
        torch.set_num_threads(1)                         # N workers: one CPU thread each (the GPU does the work)
    from gnrx.gpu import limit_gpu_memory
    limit_gpu_memory(a.device)
    if torch.device(a.device).type == "cuda":
        torch.backends.cudnn.benchmark = os.environ.get("GNRX_DETERMINISTIC") != "1"
        torch.backends.cuda.preferred_linalg_library("cusolver")       # small batched factorizations
    run(a, todo, name, sets)


if __name__ == "__main__":
    main()
