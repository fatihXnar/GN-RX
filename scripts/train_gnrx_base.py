"""CN-RX (Conditional Neural RX): one architecture and one training rule for every label fraction (0%, 10%, 25%,
100%). The score is classical linear RX on the pixels plus the Mahalanobis distance of the learned features
conditioned on the pixels: u = u(x) + u(f | x).

Model (all scores at the input resolution, 64x64):
  encoder   U-Net down path (levels 64, 32, 16[, 8] px; GN-RX uses 3 levels, this script defaults to 4), each level -> 1x1 conv to d -> bilinear upsampling
  f         the levels concatenated, (B, d L, H, W)
  pixel     u_x  = classical in-crop RX on the pixels x (each crop is its own background), fixed.
            Covariance + 0.03 (trace / 3) I: shrinkage for the ill-conditioned colour direction, chosen on the
            validation split. No low-rank truncation (it removes the low-variance directions where anomalies
            stand out). chol_inverse raises the ridge only if a factorization fails (numerical guard).
  feature   u_fx = u_ref([x, f]) - u_ref(x): what the features add beyond the pixels, against a reference
            background (exact Mahalanobis split for a concatenated vector, one joint covariance for all levels)
  logit     a log(1 + u_x) + b (log(1 + u_fx) - log 2) - t,   a = exp(a0) > 0,   b >= 0 starts at 0
  computed  u_fx in the direct Schur form |G [x, f] + g|^2 / d_f (gnrx/fastmath.py), the same value without the
            subtraction; the input covariance inverted in closed form for 3 channels; at test time the maps of each
            level are merged (FOLD) and, on the CPU, the encoder runs channels-last (CL). LEGACY = the earlier
            computation (difference of two distances, chol_inverse), for timing and tests.
The feature term is centred at its background level, so raising b does not lift all logits at once.
With no labels nothing is fitted (b stays 0), so the score is exactly classical RX on the pixels.
The scalars a, b, t use learning rate 1e-2, the encoder 1e-3.

Reference background: weighted mean and covariance of [x, f] over the batch, no gradient, running average
(momentum 0.02) used for training and test. One forward pass per step: the batch is scored against the current
reference, then the reference is updated from the same features. Weights: 1 - y on labeled crops, 1 - P on unlabeled crops.
Batches: 8 labeled crops (100%), 4 labeled + 4 unlabeled (10%, 25%), 8 unlabeled (0%).
Loss on the labeled crops only: 0.5 (BCE + Dice) + 0.01 TV + relu(mean P - 0.10). No self-training.
Labeled subset: the same seeded subset as train_fair.py.
Example:
  python scripts/train_gnrx_base.py --sets ../Data/Synthetic/Cache/mixed_v1 --out runs/supervised --materials Asphalt
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from gnrx.controls import _double_conv
from gnrx.data.textures import MATERIALS, load_set
from gnrx.evaluate import auprc, auroc
from gnrx.layer import flatten_positions
from gnrx.results import write_result
from gnrx.weights import save_weights, weight_path
from gnrx.fastmath import schur_map, spd_inverse
from gnrx.fastmath import chol_inverse
from gnrx.losses import pixel_loss, tv2d
from gnrx.evaluate import per_kind


PIXEL_RIDGE = float(__import__("os").environ.get("GNRX_PIXEL_RIDGE", 0.03))  # in-crop pixel RX: ridge * (trace / c) I,
#   chosen on the validation split; GNRX_PIXEL_RIDGE overrides it (tests only)
REF_RIDGE = 1e-3       # reference covariance of [x, f]: ridge * (mean diagonal) I
# GNRX_LEGACY=1 (or LEGACY[0] = True): the computation before the Nov. 2026 speed-up (same model and values up to
# float rounding; for timing comparisons and tests). The default is the faster, exact form (gnrx/fastmath.py).
LEGACY = [__import__("os").environ.get("GNRX_LEGACY") == "1"]
# FOLD[0] (GNRX_FOLD=1 sets it, GNRX_FOLD=0 clears it): in evaluation mode, the projection of each level, the
# feature part of the Schur map and the residual head are merged into one 1 x 1 map per level, applied at the
# resolution of that level before the bilinear resizing (all linear, so the same values up to rounding; see
# GNRXBase.score_folded).
FOLD = [__import__("os").environ.get("GNRX_FOLD", "1") == "1"]
# CL[0]: the encoder runs in the channels-last memory layout (NHWC). True / False, or None (default, "auto"): on the
# CPU only, where it was measured faster (oneDNN; e.g. CN-RX S at 512 x 512, one thread: 230 -> 155 ms, the same
# values); on the GPU after the timing (benchmark_models --speed-variants). GNRX_CHANNELS_LAST=1 / 0 forces it.
# Same values up to rounding; not inside packed (vmap) training.
CL = [{"1": True, "0": False}.get(__import__("os").environ.get("GNRX_CHANNELS_LAST", "auto"))]


MLP_TERMS = {"ufx": 1, "uf": 1, "ms": 3}          # inputs of the MLP head besides f and log1p(u_x)
MS_WINDOWS = (8, 16, 32)


def local_rx_terms(x: torch.Tensor, ridge: float = PIXEL_RIDGE) -> torch.Tensor:
    """log1p of the input RX in local windows of 8, 16, 32 pixels, minus log 2: (B, c, H, W) -> (B, 3, H, W)."""
    from gnrx.local_rx import local_rx
    return torch.stack([torch.log1p(local_rx(x, w, ridge).to(x.dtype)) for w in MS_WINDOWS], 1) - math.log(2.0)


def _layout(x: torch.Tensor) -> torch.Tensor:
    if LEGACY[0]:                                  # the computation before the speed-up: NCHW
        return x
    on = CL[0] if CL[0] is not None else x.device.type == "cpu"
    if on and x.dim() == 4 and not torch._C._functorch.is_batchedtensor(x):
        return x.contiguous(memory_format=torch.channels_last)
    return x


def _proj(conv: torch.nn.Conv2d, h: torch.Tensor) -> torch.Tensor:
    """A 1 x 1 convolution. For inference on a CPU in the channels-last layout it is one matrix product over the
    positions (oneDNN otherwise falls back to a slow kernel for the narrow projections: 768 x 768, 8 -> 4 channels,
    6 ms of the 80 ms encoder); the same values up to rounding, channels-last output."""
    if (h.requires_grad or h.device.type != "cpu" or LEGACY[0] or h.dim() != 4
            or torch._C._functorch.is_batchedtensor(h) or not h.is_contiguous(memory_format=torch.channels_last)):
        return conv(h)
    B, C, H, W = h.shape
    y = torch.addmm(conv.bias, h.permute(0, 2, 3, 1).reshape(-1, C), conv.weight.view(conv.out_channels, C).t())
    return y.view(B, H, W, conv.out_channels).permute(0, 3, 1, 2)


def in_crop_rx(x: torch.Tensor, ridge: float = PIXEL_RIDGE) -> torch.Tensor:
    """Classical RX on the pixels, each crop its own background. x (B, c, H, W) -> u (B, N), mean about 1.
    Computed in image layout with a closed-form inverse for up to 3 channels and no host sync (gnrx/fastmath.py);
    LEGACY: positions first, Cholesky inverse with a sync."""
    if not LEGACY[0]:
        B, c = x.shape[:2]
        Z = x.reshape(B, c, -1)
        Z = Z - Z.mean(2, keepdim=True)
        C = Z @ Z.transpose(1, 2) / Z.shape[2]
        C = C + ridge * C.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(c, device=x.device, dtype=x.dtype)
        return ((spd_inverse(C) @ Z) * Z).sum(1) / c
    P = flatten_positions(x)
    Z = P - P.mean(1, keepdim=True)
    C = Z.transpose(1, 2) @ Z / Z.shape[1]
    c = P.shape[2]
    C = C + ridge * C.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(c, device=x.device)
    return torch.einsum("bnd,bde,bne->bn", Z, chol_inverse(C), Z) / c


TERMS = ("cond", "feat", "joint")


def feature_term(term, u_joint, u_xref, Z, C, c, df):
    """The feature term per pixel, mean about 1 on the background. Z (..., c + df) centred, C regularized."""
    if term == "cond":
        return (u_joint - u_xref).clamp(min=0) / df
    if term == "joint":
        return u_joint / (c + df)
    Zf = Z[..., c:]
    Cf = C[..., c:, c:]
    inv = chol_inverse(Cf) if Cf.dim() == 2 else stacked_inv(Cf)
    return (((Zf @ inv) if Cf.dim() == 2 else (Zf @ inv[:, None])) * Zf).sum(-1) / df


def stacked_inv(C):
    from gnrx.packed import stacked_chol_inverse
    return stacked_chol_inverse(C)


def _dilated_conv(c_in: int, c_out: int, groups: int = 8, dil: int = 2) -> torch.nn.Sequential:
    """As _double_conv with dilation 2 (receptive field of a 5 x 5 kernel, same parameters)."""
    nn = torch.nn
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=dil, dilation=dil, padding_mode="reflect"),
                         nn.GroupNorm(math.gcd(groups, c_out), c_out), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, padding=dil, dilation=dil, padding_mode="reflect"),
                         nn.GroupNorm(math.gcd(groups, c_out), c_out), nn.GELU())


class GlobalContext(torch.nn.Module):
    """Attention from every position to a pooled map (at most pool x pool positions) plus a pointwise MLP, both
    residual with zero-initialized output layers (the block starts as the identity). No position encoding, so the
    block works on any image size. Only 1 x 1 convolutions, so packed training (vmap) works unchanged."""

    def __init__(self, c: int, heads: int = 4, pool: int = 16):
        super().__init__()
        nn = torch.nn
        self.h, self.pool = heads, pool
        self.n1, self.n2 = nn.GroupNorm(1, c), nn.GroupNorm(1, c)
        self.q, self.kv, self.o = nn.Conv2d(c, c, 1), nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.mlp = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, c, 1))
        for z in (self.o, self.mlp[2]):
            nn.init.zeros_(z.weight); nn.init.zeros_(z.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.n1(x)
        q = self.q(t).reshape(B, self.h, C // self.h, H * W)
        p = F.adaptive_avg_pool2d(t, (min(H, self.pool), min(W, self.pool)))
        k, v = self.kv(p).reshape(B, 2, self.h, C // self.h, -1).unbind(1)
        a = torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) / math.sqrt(C // self.h), -1)
        x = x + self.o(torch.einsum("bhnm,bhdm->bhdn", a, v).reshape(B, C, H, W))
        return x + self.mlp(self.n2(x))


GN_ROWS = 1 << 18   # values per group from which _run_block normalizes with one parallel reduction (inference, GPU)


def _run_block(block: torch.nn.Sequential, h: torch.Tensor) -> torch.Tensor:
    """block(h). For inference on the GPU with large groups, each GroupNorm is computed as one var_mean over the
    groups and one fused scale-and-shift: the GroupNorm kernel of PyTorch reduces each (image, group) row with one
    thread block, so a single large image keeps a few of the GPU's processors busy (768 x 768, eight groups of one
    channel: 1.3 ms of the 5.8 ms of GN-RX). The same values up to rounding (tests/test_fast_infer.py)."""
    if (not h.is_cuda or torch.is_grad_enabled() or LEGACY[0] or torch._C._functorch.is_batchedtensor(h)
            or h[0].numel() < GN_ROWS):
        return block(h)
    for layer in block:
        if isinstance(layer, torch.nn.GroupNorm) and h[0].numel() // layer.num_groups >= GN_ROWS:
            B, C, G = h.shape[0], h.shape[1], layer.num_groups
            var, mean = torch.var_mean(h.reshape(B, G, -1), dim=2, unbiased=False)
            scale = torch.rsqrt(var + layer.eps).repeat_interleave(C // G, 1) * layer.weight
            shift = layer.bias - mean.repeat_interleave(C // G, 1) * scale
            h = torch.addcmul(shift[:, :, None, None], h, scale[:, :, None, None])
        else:
            h = layer(h)
    return h


_RESIZE = {}


def _resize_matrix(n_in: int, n_out: int, device, dtype) -> torch.Tensor:
    """(n_out, n_in) weights of bilinear resizing along one axis, as F.interpolate(mode="bilinear",
    align_corners=False) computes them: source position (i + 0.5) n_in / n_out - 0.5, clamped below at 0, linear
    between its two neighbours (the last one repeated at the border)."""
    key = (n_in, n_out, device, dtype)
    if key not in _RESIZE:
        src = ((torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5).clamp(min=0.0)
        i0 = src.floor().long().clamp(max=n_in - 1)
        i1 = (i0 + 1).clamp(max=n_in - 1)
        lam = src - i0
        A = torch.zeros(n_out, n_in, dtype=torch.float64)
        A[torch.arange(n_out), i0] += 1 - lam
        A[torch.arange(n_out), i1] += lam
        _RESIZE[key] = A.to(device, dtype)
    return _RESIZE[key]


def resize(x: torch.Tensor, size) -> torch.Tensor:
    """F.interpolate(x, size, mode="bilinear", align_corners=False). With deterministic algorithms on the GPU and a
    gradient, as two small matrix products (rows, then columns): the deterministic backward of PyTorch's bilinear
    resizing accumulates through a sorted index_put (UnsafeIndexBackward0), which made a KolektorSDD2 training step
    3x slower (19 Nov: 243 against 76 ms). The same values up to rounding (tests/test_fast_infer.py)."""
    H, W = int(size[0]), int(size[1])
    if (x.shape[-2], x.shape[-1]) == (H, W):
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    if not (x.is_cuda and torch.is_grad_enabled() and torch.are_deterministic_algorithms_enabled()):
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    Ah = _resize_matrix(x.shape[-2], H, x.device, x.dtype)
    Aw = _resize_matrix(x.shape[-1], W, x.device, x.dtype)
    return torch.matmul(torch.matmul(Ah, x), Aw.t())


def pool2(h: torch.Tensor) -> torch.Tensor:
    """F.max_pool2d(h, 2). Without a gradient on a CPU: the maximum of the four shifted views, the same values
    in a fraction of the time (the pooling of PyTorch took as long as the largest convolution of the encoder)."""
    if h.requires_grad or h.device.type != "cpu" or h.shape[-1] % 2 or h.shape[-2] % 2:
        return F.max_pool2d(h, 2)
    return torch.maximum(torch.maximum(h[..., ::2, ::2], h[..., ::2, 1::2]),
                         torch.maximum(h[..., 1::2, ::2], h[..., 1::2, 1::2]))


class GNRXBase(torch.nn.Module):
    def __init__(self, in_channels: int, levels: int = 4, width: int = 16, d: int = 8, momentum: float = 0.02,
                 ridge: float = REF_RIDGE, pixel_ridge: float = PIXEL_RIDGE, term: str = "cond", use_ux: bool = True,
                 res_head: bool = False, dilate: bool = False, attn: int = 0, mlp_in: tuple | list | None = None,
                 mlp_hidden: int = 16):
        """term: the feature term of the score (ablation, scripts/train_packed.py --variant):
          cond   Schur conditional term, features given the pixel values (CN-RX)
          feat   Mahalanobis distance of the features alone, not conditioned on the pixels
          joint  Mahalanobis distance of pixels and features together
        use_ux=False drops the in-crop RX term.
        res_head=True adds a residual pointwise head g(f) (1x1 convolution on the features) to the logit. It starts
        at zero, so the untrained model is still classical RX, and labels can then use the features freely.
        Larger encoders (scripts/train_packed.py --width --d --dilate --attn): width of the first level (doubled per
        level), d feature channels per level, dilate=True uses dilation 2 in the last level (larger receptive field,
        no extra parameters), attn > 0 adds that many global-context blocks after the last level (attention to a
        pooled map of at most 16 x 16 positions, so any image size works; output layers start at zero).
        mlp_in (a tuple, possibly empty): an MLP head instead of the linear residual head, per position
        (1 x 1 convolutions): g([f, log1p(u_x) - log 2, extra RX terms]) with one hidden layer of mlp_hidden GELU
        units and its output layer at zero, so the untrained model is still classical RX. The extra terms
        (MLP_TERMS): "ufx" the conditional feature term, "uf" the feature distance not conditioned on x,
        "ms" the input RX in local windows of 8, 16 and 32 pixels (three terms). With the MLP the logit is
        a log1p(u_x) - t + g(...) (b stays 0: the MLP gets the feature term as an input)."""
        super().__init__()
        if term not in TERMS:
            raise ValueError(f"term must be one of {TERMS}")
        self.term, self.use_ux = term, use_ux
        w = [width * 2 ** k for k in range(levels)]
        self.blocks = torch.nn.ModuleList([(_dilated_conv if dilate and k == levels - 1 else _double_conv)(
            in_channels if k == 0 else w[k - 1], w[k]) for k in range(levels)])
        self.width, self.d, self.dilate, self.n_attn = width, d, dilate, attn
        self.pyramid = 1                                # train_gnrx --pyramid: scales of the input (see features)
        self.attn = torch.nn.ModuleList([GlobalContext(w[-1]) for _ in range(attn)])
        self.proj = torch.nn.ModuleList([torch.nn.Conv2d(c, d, 1) for c in w])
        self.a0 = torch.nn.Parameter(torch.zeros(()))
        self.b = torch.nn.Parameter(torch.zeros(()))   # b >= 0 (clamped), starts at 0
        self.t = torch.nn.Parameter(torch.tensor(math.log1p(3.0)))
        self.c, self.df, self.momentum, self.ridge, self.pixel_ridge = in_channels, d * levels, momentum, ridge, pixel_ridge
        Dt = in_channels + d * levels
        self.register_buffer("mu", torch.zeros(Dt))
        self.register_buffer("C", torch.eye(Dt))
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))
        self.res_head = res_head
        self.mlp_in = None if mlp_in is None else tuple(mlp_in)
        if self.mlp_in is not None:
            k = 1 + sum(MLP_TERMS[n] for n in self.mlp_in)
            self.mlp1 = torch.nn.Conv2d(d * levels + k, mlp_hidden, 1)
            self.mlp2 = torch.nn.Conv2d(mlp_hidden, 1, 1)
            torch.nn.init.zeros_(self.mlp2.weight); torch.nn.init.zeros_(self.mlp2.bias)
        if res_head:
            self.head = torch.nn.Conv2d(d * levels, 1, 1)
            torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)

    def features(self, x):
        """The projected multiscale features (B, d levels, H, W). pyramid S > 1 (train_gnrx --pyramid, 2026-11-16):
        the same encoder also reads the input averaged over 2 x 2, ..., 2^(S-1) x 2^(S-1) blocks; the features of
        every scale are resized to the input grid and summed (no extra parameters, a wider receptive field)."""
        S = getattr(self, "pyramid", 1)
        if S <= 1:
            return self._features(x)
        f = self._features(x)
        for k in range(1, S):
            xs = F.avg_pool2d(x, 2 ** k, ceil_mode=True)
            f = f + resize(self._features(xs), x.shape[2:])
        return f

    def _features(self, x):
        out, h, size = [], _layout(x), x.shape[2:]
        for k, block in enumerate(self.blocks):
            h = _run_block(block, h if k == 0 else pool2(h))
            if k == len(self.blocks) - 1:
                for blk in self.attn:
                    h = blk(h)
            p = _proj(self.proj[k], h)
            # at the input size, bilinear resizing is the identity (same values): skipped (LEGACY: resized)
            out.append(p if p.shape[2:] == size and not LEGACY[0] else
                       resize(p, size))
        return torch.cat(out, 1)

    def linear_map(self):
        """(G, g) of the conditional feature term, u_fx = |G [x, f] + g|^2 / d_f (gnrx/fastmath.schur_map), from
        the current reference. In evaluation mode it is kept until the reference changes."""
        key = (self.C._version, self.mu._version, self.C.data_ptr(), self.C.dtype, self.C.device)
        cache = getattr(self, "_lmap", None)
        if not self.training and cache is not None and cache[0] == key:
            return cache[1]
        Cr = self.C + self.ridge * self.C.diagonal().mean() * torch.eye(self.C.shape[0], device=self.C.device,
                                                                       dtype=self.C.dtype)
        out = schur_map(Cr, self.mu, self.c)
        self._lmap = None if self.training else (key, out)
        self._split = None
        return out

    def folded_maps(self, G, g):
        """Per level k: the kernel (df [+1], w_k, 1, 1) and bias of [G_f,k P_k; v_k^T P_k] (feature part of the Schur
        map, and the residual head, after the projection of the level), plus the input part G_x (df, c, 1, 1) and
        the constant g + head bias. Kept with the cached map in evaluation mode."""
        fm = getattr(self, "_fold", None)
        if fm is not None and fm[0] is G and fm[1] == self._param_key():
            return fm[2]
        d, c = self.d, self.c
        Gf = G[:, c:]
        maps = []
        for k, pr in enumerate(self.proj):
            Wk, bk = pr.weight[:, :, 0, 0], pr.bias                  # (d, w_k), (d,)
            Gk = Gf[:, k * d:(k + 1) * d]                              # (df, d)
            M, m = Gk @ Wk, Gk @ bk
            if self.res_head:
                v = self.head.weight[0, k * d:(k + 1) * d, 0, 0]       # (d,)
                M = torch.cat([M, (v @ Wk)[None]], 0)
                m = torch.cat([m, (v @ bk)[None]], 0)
            Gv = Gk if not self.res_head else torch.cat([Gk, v[None]], 0)                  # (df [+1], d)
            maps.append((M[:, :, None, None].contiguous(), m.contiguous(), Gv[:, :, None, None].contiguous()))
        const = g if not self.res_head else torch.cat([g, self.head.bias])
        out = (maps, G[:, :c, None, None].contiguous(), const)
        self._fold = (G, self._param_key(), out)
        return out

    def _param_key(self):
        ps = list(self.proj.parameters()) + (list(self.head.parameters()) if self.res_head else [])
        return tuple((p.data_ptr(), p._version) for p in ps)

    @torch.no_grad()
    def score_folded(self, x, u_x):
        """Evaluation-mode score with merged maps (FOLD). [G_f f; head(f)] = sum_k [G_f,k; v_k] p_k with p_k the
        projected (and resized) features of level k. At the input size, the projection is merged into this map
        (M_k = [G_f,k; v_k] P_k); the coarser levels are resized with their d projected channels first (resizing
        more channels would cost more than it saves). The concatenated feature map f is never formed. The same
        values up to rounding."""
        B, _, H, W = x.shape
        u_x = u_x.reshape(B, H, W) if self.use_ux else torch.zeros(B, H, W, device=x.device, dtype=x.dtype)
        G, g = self.linear_map()
        maps, Gx, const = self.folded_maps(G, g)
        acc, h, size = None, _layout(x), x.shape[2:]
        for k, block in enumerate(self.blocks):
            h = block(h if k == 0 else pool2(h))
            if k == len(self.blocks) - 1:
                for blk in self.attn:
                    h = blk(h)
            if h.shape[2:] == size:                       # at the input size: one merged map
                q = F.conv2d(h, maps[k][0], maps[k][1])
            else:                                          # resize the d projected channels, then map them
                p = F.interpolate(self.proj[k](h), size=size, mode="bilinear", align_corners=False)
                q = F.conv2d(p, maps[k][2])
            acc = q if acc is None else acc.add_(q)
        df = self.df
        acc[:, :df] += F.conv2d(x, Gx)
        acc += const[None, :, None, None]
        r = acc[:, :df]
        u_fx = (r * r).sum(1) / df
        logit = torch.exp(self.a0) * torch.log1p(u_x) + self.b * (torch.log1p(u_fx) - math.log(2.0)) - self.t
        if self.res_head:
            logit = logit + acc[:, df]
        self.last_phi = None
        return logit, u_x, u_fx

    def split_map(self, G):
        """The feature and input parts of G as contiguous 1 x 1 convolution kernels (kept with the cached map)."""
        sp = getattr(self, "_split", None)
        if sp is None or sp[0] is not G:
            sp = (G, G[:, self.c:, None, None].contiguous(), G[:, :self.c, None, None].contiguous())
            if not self.training:
                self._split = sp
        return sp[1], sp[2]

    @torch.no_grad()
    def update_reference(self, Phi: torch.Tensor, w: torch.Tensor):
        """Phi (B, N, Dt) without gradient, w (B, N) background weights."""
        f, ww = Phi.flatten(0, 1), w.flatten()
        ww = ww / ww.sum()
        mu = ww @ f
        Zc = f - mu
        C = (Zc * ww[:, None]).T @ Zc
        ready = getattr(self, "_ready", None)          # a Python copy of the buffer: no host sync per step
        if ready is None or LEGACY[0]:
            ready = bool(self.ready)
        if not ready:
            self.mu.copy_(mu); self.C.copy_(C); self.ready.fill_(True)
        else:
            self.mu.lerp_(mu, self.momentum); self.C.lerp_(C, self.momentum)
        self._ready = True

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._ready = None                            # read from the loaded buffer at the next update

    def phi(self, x):
        return torch.cat([flatten_positions(x), flatten_positions(self.features(x))], 2)

    def forward(self, x):
        """Scores against the current reference. Keeps the features (no gradient) for update_reference.
        Returns logit, u_x, u_fx (B, H, W)."""
        return self.score(x, in_crop_rx(x, self.pixel_ridge))

    def score(self, x, u_x):
        """As forward, with a given input term u_x (B, N) or (B, H, W), e.g. RX in local windows of a large image.
        The conditional term (term "cond") is computed in its direct Schur form (linear_map; the same values up to
        float rounding, without host syncs). In evaluation mode the features stay in image layout and are not kept;
        in training mode they are kept (last_phi, positions first) for update_reference. LEGACY, and the ablation
        terms "feat" and "joint": the two distances and their difference, as before."""
        if LEGACY[0] or self.term != "cond":
            return self._score_legacy(x, u_x)
        if self.mlp_in is not None:
            return self._score_mlp(x, u_x)
        if FOLD[0] and not self.training and not torch.is_grad_enabled():
            return self.score_folded(x, u_x)
        B, _, H, W = x.shape
        u_x = u_x.reshape(B, H, W) if self.use_ux else torch.zeros(B, H, W, device=x.device, dtype=x.dtype)
        G, g = self.linear_map()
        c = self.c
        if self.training:
            Phi = self.phi(x)                           # (B, N, c + df); subclasses may keep it (train_gnrx_g)
            self.last_phi = Phi.detach()
            r = Phi @ G.transpose(0, 1) + g             # (B, N, df)
            u_fx = (r * r).sum(-1).view(B, H, W) / self.df
            f = Phi[..., c:].transpose(1, 2).reshape(B, self.df, H, W) if self.res_head else None
        else:
            self.last_phi = None
            f = self.features(x)                        # (B, df, H, W)
            Gf, Gx = self.split_map(G)
            r = F.conv2d(f, Gf, g) + F.conv2d(x, Gx)   # contiguous 1 x 1 kernels (a sliced view is slow on CPU)
            u_fx = (r * r).sum(1) / self.df
        logit = torch.exp(self.a0) * torch.log1p(u_x) + self.b * (torch.log1p(u_fx) - math.log(2.0)) - self.t
        if self.res_head:
            logit = logit + self.head(f)[:, 0]
        return logit, u_x, u_fx

    def mlp_head(self, f, terms):
        """f (B, df, H, W), terms (B, k, H, W) -> (B, H, W)."""
        return self.mlp2(F.gelu(self.mlp1(torch.cat([f, terms], 1))))[:, 0]

    def mlp_terms(self, x, f, u_x, u_fx):
        """The scalar inputs of the MLP head, (B, k, H, W): log1p(u_x) - log 2 and the extra terms of mlp_in."""
        B, _, H, W = x.shape
        out = [torch.log1p(u_x)[:, None] - math.log(2.0)]
        for n in self.mlp_in:
            if n == "ufx":
                out.append(torch.log1p(u_fx)[:, None] - math.log(2.0))
            elif n == "uf":
                C = self.C + self.ridge * self.C.diagonal().mean() * torch.eye(self.C.shape[0], device=x.device,
                                                                              dtype=self.C.dtype)
                Zf = f.flatten(2).transpose(1, 2) - self.mu[self.c:]
                u_f = ((Zf @ spd_inverse(C[self.c:, self.c:])) * Zf).sum(-1) / self.df
                out.append(torch.log1p(u_f).view(B, 1, H, W) - math.log(2.0))
            elif n == "ms":
                out.append(local_rx_terms(x, self.pixel_ridge).detach())
        return torch.cat(out, 1)

    def _score_mlp(self, x, u_x):
        """CN-RX with the MLP head (mlp_in): logit = a log1p(u_x) - t + g([f, RX terms])."""
        B, _, H, W = x.shape
        u_x = u_x.reshape(B, H, W) if self.use_ux else torch.zeros(B, H, W, device=x.device, dtype=x.dtype)
        G, g = self.linear_map()
        Phi = self.phi(x)
        self.last_phi = Phi.detach() if self.training else None
        r = Phi @ G.transpose(0, 1) + g
        u_fx = (r * r).sum(-1).view(B, H, W) / self.df
        f = Phi[..., self.c:].transpose(1, 2).reshape(B, self.df, H, W)
        logit = torch.exp(self.a0) * torch.log1p(u_x) - self.t + self.mlp_head(f, self.mlp_terms(x, f, u_x, u_fx))
        return logit, u_x, u_fx

    def _score_legacy(self, x, u_x):
        B, _, H, W = x.shape
        u_x = u_x.reshape(B, H * W)
        Phi = self.phi(x)                               # (B, N, c + df); subclasses may keep it (train_gnrx_g)
        self.last_phi = Phi.detach()
        C = self.C + self.ridge * self.C.diagonal().mean() * torch.eye(self.C.shape[0], device=x.device)
        Z = Phi - self.mu
        u_joint = ((Z @ chol_inverse(C)) * Z).sum(-1)
        Zx, Cx = Z[..., :self.c], C[:self.c, :self.c]
        u_xref = ((Zx @ chol_inverse(Cx)) * Zx).sum(-1)
        u_fx = feature_term(self.term, u_joint, u_xref, Z, C, self.c, self.df)
        if not self.use_ux:
            u_x = torch.zeros_like(u_x)
        # the feature term is centred at the background mean (u_fx is about 1 on the background), so b only
        # rewards separation and does not shift all logits at once
        logit = torch.exp(self.a0) * torch.log1p(u_x) + self.b * (torch.log1p(u_fx) - math.log(2.0)) - self.t
        logit = logit.view(B, H, W)
        if self.res_head:
            f = Phi[..., self.c:].transpose(1, 2).reshape(B, self.df, H, W)
            logit = logit + self.head(f)[:, 0]
        return logit, u_x.view(B, H, W), u_fx.view(B, H, W)


def train(X, Y, fraction, steps, seed, device, levels=4, batch=8, lam_tv=0.01, lam_area=1.0, rho=0.10):
    torch.manual_seed(seed)
    n = len(X)
    labeled = torch.zeros(n, dtype=torch.bool)
    labeled[torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))[:round(fraction * n)]] = True
    L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
    m = GNRXBase(X.shape[1], levels).to(device)
    params = [p for p in m.parameters() if p.requires_grad]
    scal = [m.a0, m.b, m.t]
    opt = torch.optim.Adam([{"params": [p for p in params if all(p is not q for q in scal)], "lr": 1e-3},
                            {"params": scal, "lr": 1e-2}])
    gen = torch.Generator().manual_seed(seed)
    nl = batch if len(U_idx) == 0 else (0 if len(L_idx) == 0 else batch // 2)
    if nl == 0:
        steps = min(steps, 300)                         # nothing to fit: only the reference statistics
    m.train()
    for _ in range(steps):
        parts = []
        if nl:
            parts.append(L_idx[torch.randint(len(L_idx), (nl,), generator=gen)])
        if batch - nl:
            parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
        idx = torch.cat(parts)
        x, y = X[idx].to(device), Y[idx].to(device).float()
        is_lab = torch.zeros(batch, dtype=torch.bool, device=device)
        is_lab[:nl] = True
        if not bool(m.ready):                           # first batch: start the reference (unlabeled weight 1)
            with torch.no_grad():
                m.update_reference(m.phi(x), torch.where(is_lab[:, None, None], 1.0 - y, torch.ones_like(y))
                                   .flatten(1).clamp(min=0.02))
        logit, _, _ = m(x)                              # one forward pass: scores against the current reference
        with torch.no_grad():                           # then update it, weights 1 - y (labeled), 1 - P (unlabeled)
            w = torch.where(is_lab[:, None, None], 1.0 - y, 1.0 - torch.sigmoid(logit)).flatten(1).clamp(min=0.02)
            m.update_reference(m.last_phi, w)
        if nl == 0:
            continue
        log_P = F.logsigmoid(logit[:nl])
        P = log_P.exp()
        loss = (pixel_loss(log_P, y[:nl]) + lam_tv * tv2d(P) + lam_area * F.relu(P.flatten(1).mean(1) - rho)).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        with torch.no_grad():
            m.a0.clamp_(min=-3.0); m.b.clamp_(min=0.0)
    return m.eval(), sum(p.numel() for p in params)


@torch.no_grad()
def predict(m, X, device):
    t0 = time.time()
    bs = max(1, int(50 * (64 / X.shape[-1]) ** 2))                     # batch by resolution
    s = torch.cat([m(X[i:i + bs].to(device))[0].float().cpu() for i in range(0, len(X), bs)])
    return s, (time.time() - t0) / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.0, 0.1, 0.25, 1.0])
    ap.add_argument("--levels", nargs="+", type=int, default=[4])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from gnrx.gpu import limit_gpu_memory
    limit_gpu_memory(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    sets = Path(a.sets)
    mats = [m for m in MATERIALS if (sets / m / "train.pt").exists()] if a.materials == ["all"] else a.materials
    for mat in mats:
        X, Y, _ = load_set(sets / mat, "Train")
        Xt, Yt, Kt = load_set(sets / mat, "Test")
        out = Path(a.out) / mat
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"results_s{a.seed}.json"
        for frac in a.fractions:
            for L in a.levels:
                name = f"CN-RX ({L} levels) {frac:.0%}"
                res = json.loads(path.read_text()) if path.exists() else {}
                if name in res:
                    continue
                t0 = time.time()
                try:
                    m, n = train(X, Y, frac, a.steps, a.seed, a.device, levels=L)
                    s, t_inf = predict(m, Xt, a.device)
                except Exception as e:
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        raise
                    print(f"{mat} {name}: FAILED ({type(e).__name__}: {e})", flush=True)
                    continue
                r = {"AUPRC": auprc(s, Yt), "AUROC": auroc(s, Yt), "per kind": per_kind(s, Yt, Kt), "parameters": n,
                     "steps": a.steps, "train seconds": time.time() - t0, "inference ms per crop": 1000 * t_inf,
                     "a": float(torch.exp(m.a0).detach()), "b": float(m.b.detach())}
                wp = save_weights(weight_path(a.out, mat, name, a.seed), "GNRXBase", {"in_channels": m.c, "levels": L},
                                  {"model": m})
                r["weights"] = str(wp.relative_to(a.out))
                write_result(path, name, r, float(Yt.float().mean()))   # locked, atomic (several jobs write here)
                print(f"{mat} {name}: AUPRC {r['AUPRC']:.3f} b={r['b']:.2f} ({r['train seconds']:.0f} s, "
                      f"{r['inference ms per crop']:.2f} ms/crop, {n} params)", flush=True)


if __name__ == "__main__":
    main()
