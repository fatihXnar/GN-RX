"""Packed training of the synthetic texture study: all materials and seeds of one model and one label fraction in
one process and one pass per step (gnrx/packed.py).

Kinds and the scripts they replace (same models, same batches, same results files and names):
  base   scripts/train_gnrx_base.py --levels 3                       fractions > 0
  PW, UN scripts/train_fair.py --variants PW / UN               fractions > 0
  mae    scripts/train_gnrx_ae.py --configs 1:0 (0% labels, reconstruction head)
  pre    scripts/train_gnrx_ae.py --configs 0:0 --pretrain-steps N (pretrained with the head, then fine-tuned)
Each model keeps its own initialization, batches, masks, gradient clipping, and Adam state, so the results equal
those of the separate scripts up to floating-point rounding (tests/test_packed.py).
Models that are already in their results file are skipped. --pack limits the number of models per pass. Packing only
pays for small crops, where one model leaves the GPU idle: for crops of PACK_MAX_SIDE (256) pixels or more, one model
on its own already fills the GPU, so these are always trained one model per pass (packing would only multiply the
memory).
Speed (Nov. 2026; the same training up to rounding): the CN-RX step is computed without host syncs, recorded once as
a CUDA graph and replayed for crops below PACK_MAX_SIDE (StepGraph, checked against the eager step at the start of
each run), and Adam is fused on CUDA. Switches: GNRX_TRAIN_GRAPH=0, GNRX_FUSED_ADAM=0, GNRX_LEGACY=1.
The weights of every model are saved to <out>/<Material>/weights/ (gnrx/weights.py, load_model).
"train seconds" is the packed training time divided by the number of models in the pass.
Example:
  python scripts/train_packed.py --kind base --fraction 0.1 --sets ../Data/Synthetic/Cache/mixed_v2 \
      --out runs/mixed_v2/supervised --device cuda
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from gnrx.data.textures import MATERIALS, load_set
from gnrx.evaluate import auprc, auroc
from gnrx.fastmath import schur_map, spd_inverse
from gnrx.packed import Packed, stacked_chol_inverse
from gnrx.results import write_result
from gnrx.weights import save_weights, weight_path
import train_gnrx_base as TC
import train_gnrx_ae as AE
import train_gnrx_g as TG
import train_fair as TF
from gnrx.losses import pixel_loss, tv2d
from gnrx.evaluate import per_kind

SCALARS = ("m.a0", "m.b", "m.t")


class CNWrap(torch.nn.Module):
    """CN-RX encoder (m) and, for the reconstruction head, the per-pixel decoder (dec)."""

    def __init__(self, m, dec=None):
        super().__init__()
        self.m = m
        if dec is not None:
            self.dec = dec

    def features(self, x):
        return self.m.features(x)

    def recon(self, x):
        return self.dec(self.m.features(x))

    def refine(self, z):                                  # train_gnrx --refine (GNRXNet.m.refine)
        return self.m.refine(z)

    def imghead(self, q):                                 # train_gnrx --img-head (GNRXNet.m.imghead)
        return self.m.imghead(q)


class Out0(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


# ----------------------------------------------------------------------------------------------- data
class Pool:
    """All training crops of the materials in one tensor on the device, with per-material offsets."""

    def __init__(self, data: dict, device):
        self.off, xs, ys, o = {}, [], [], 0
        # GNRX_POOL_CPU=1: the crops stay in CPU memory in float16 and each batch is moved to the device (for large
        # inputs, e.g. 768 x 768 images, that do not fit into the GPU memory)
        self.cpu = os.environ.get("GNRX_POOL_CPU") == "1"
        self.dev = torch.device(device)
        for mat, (X, Y) in data.items():
            self.off[mat] = o
            xs.append(X); ys.append(Y if self.cpu else Y.to(X.dtype)); o += len(X)
        cat = (lambda t: t[0]) if len(xs) == 1 else torch.cat          # one material: no copy
        self.X = cat(xs).half() if self.cpu else cat(xs).to(device)
        self.Y = cat(ys) if self.cpu else cat(ys).to(device)
        self._ring = {}                                  # pinned staging buffers (CPU pool on a GPU)

    @property
    def idx_device(self):
        """Where the batch indices should live: on the CPU for a CPU pool (no device-to-host copy per step)."""
        return torch.device("cpu") if self.cpu else self.dev

    def to_device(self, t: torch.Tensor) -> torch.Tensor:
        """Copy a CPU tensor to the device through one of three pinned buffers per shape, so the copy runs
        asynchronously; a buffer is reused only after its previous copy has finished (CUDA event)."""
        if self.dev.type != "cuda":
            return t.to(self.dev)
        key = (tuple(t.shape), t.dtype)
        slots = self._ring.setdefault(key, {"i": 0, "buf": [], "ev": []})
        if len(slots["buf"]) < 3:
            slots["buf"].append(torch.empty(t.shape, dtype=t.dtype, pin_memory=True))
            slots["ev"].append(None)
        k = slots["i"] % len(slots["buf"]) if len(slots["buf"]) == 3 else len(slots["buf"]) - 1
        slots["i"] += 1
        if slots["ev"][k] is not None:
            slots["ev"][k].synchronize()                 # the copy that used this buffer three steps ago
        buf = slots["buf"][k]
        buf.copy_(t)
        out = buf.to(self.dev, non_blocking=True)
        ev = torch.cuda.Event(); ev.record(); slots["ev"][k] = ev
        return out

    def take(self, idx, which="X"):
        T = self.X if which == "X" else self.Y
        if not self.cpu:
            return T[idx]
        return self.to_device(T[idx.cpu()]).float()


def nl_of(n_lab, n_unl, batch):
    return batch if n_unl == 0 else (0 if n_lab == 0 else batch // 2)


# ----------------------------------------------------------------------------------------------- CN-RX family
def setup_base(c, n, seed, fraction, device, mae_family, init=None, levels=3, term="cond", use_ux=True,
               res_head=False):
    """As the start of train_gnrx_base.train (mae_family=False) or train_gnrx_ae.train (True), same RNG order."""
    torch.manual_seed(seed)
    labeled = torch.zeros(n, dtype=torch.bool)
    if fraction > 0:
        labeled[torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))[:round(fraction * n)]] = True
    L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
    m = (TG.GNRXBaseG if mae_family else TC.GNRXBase)(c, levels, term=term, use_ux=use_ux, res_head=res_head,
                                              mlp_in=MLP_IN[0], **ARCH)
    dec = None
    if mae_family:
        if init is not None:
            m.load_state_dict(init.state_dict())
            with torch.no_grad():
                m.a0.zero_(); m.b.zero_(); m.t.fill_(math.log1p(3.0))
        dec = torch.nn.Sequential(torch.nn.Conv2d(m.df, 32, 1), torch.nn.ReLU(), torch.nn.Conv2d(32, c, 1))
    if torch.device(device).type == "cuda":         # masks: the default generator of the device after the init
        mgen = torch.Generator(device=device); mgen.manual_seed(seed)
    else:
        mgen = torch.Generator(); mgen.set_state(torch.get_rng_state())
    gen = torch.Generator().manual_seed(seed)
    return CNWrap(m, dec).to(device), L_idx, U_idx, gen, mgen


AUGK = torch.randint(8, (100000,), generator=torch.Generator().manual_seed(4321))   # one transform per step


def dihedral(t, k):
    """One of the 8 flips / 90-degree rotations of the last two (square) dimensions."""
    t = torch.rot90(t, k % 4, dims=(-2, -1))
    return t.flip(-1) if k >= 4 else t


def AUG_TAG():
    """Since 2026-11: flips / 90-degree rotations of the labeled crops are the default (no tag); --no-augment gives
    the old setting, named '... noaug ...'."""
    return ("" if ROBUST_OPTS["aug"] else " noaug") + (" cropstd" if CROP_STD[0] else "")


# --crop-std: every crop (training and test) is standardized per channel with its
# own mean and standard deviation before the model sees it. The model is then unaffected by a gain and an offset
# of each channel of an image (brightness, contrast, colour balance). Named '... cropstd ...'; the weights keep
# "crop_std": True in their extra entries, so the evaluation scripts apply the same step (crop_standardize).
CROP_STD = [False]
CROP_STD_EPS = 1e-3


def crop_standardize(X: torch.Tensor, eps: float = CROP_STD_EPS) -> torch.Tensor:
    """(n, c, H, W) -> every crop and channel to mean 0, std 1 (float32 in, the same dtype out)."""
    Xf = X.float()
    mu = Xf.mean((2, 3), keepdim=True)
    sd = Xf.std((2, 3), keepdim=True)
    return ((Xf - mu) / (sd + eps)).to(X.dtype)


ARCH = {"width": 16, "d": 8, "dilate": False, "attn": 0}      # encoder size, set from the command line in main()
MLP_IN = [None]       # the MLP head of --variant mlp_* (train_gnrx_base.GNRXBase mlp_in), None: the linear residual head
SYN = {"bank": None, "stats": {}}                             # simulated anomalies (--kind syn)


STEPS_TAG = [""]                                              # " 6000 steps" when --steps is not 3000
LR = [1e-3]                                                   # encoder / network learning rate (--lr)
# Speed (Nov. 2026), the same training up to float rounding; environment switches for timing comparisons:
#   GNRX_TRAIN_GRAPH=0   no CUDA graph for the packed CN-RX training step (StepGraph)
#   GNRX_FUSED_ADAM=0   the default multi-tensor Adam instead of the fused one (CUDA)
GRAPH = [os.environ.get("GNRX_TRAIN_GRAPH", "1") == "1"]
FUSED_ADAM = [os.environ.get("GNRX_FUSED_ADAM", "1") == "1"]
GRAPH_TEST = [False]            # tests only: the graph logic with an eager stand-in (CPU)
LAST_STEP_MODE = [""]           # how the last packed CN-RX training ran: "eager", "graph", "eager (graph failed)"


def adam(params, device, lr=1e-3, capturable=False):
    """torch.optim.Adam; on CUDA the fused kernel (one launch for all tensors; the same update up to rounding) and,
    for a CUDA graph, the capturable form (step counts on the GPU)."""
    kw = {}
    if torch.device(device).type == "cuda":
        if FUSED_ADAM[0]:
            kw["fused"] = True
        if capturable:
            kw["capturable"] = True
    return torch.optim.Adam(params, lr=lr, **kw)


class StepGraph:
    """Runs the training step core(*inputs) eagerly or as a replayed CUDA graph.

    Small models on 64 x 64 crops leave the GPU waiting for the CPU, which launches hundreds of tiny kernels per
    step. A CUDA graph records the step once and then launches it as one unit. The step must not wait for the GPU
    (gnrx/fastmath.py) and its shapes must not change; the inputs are copied into fixed buffers before each replay.
    The first WARM steps run eagerly on a side stream (lazy initialization, Adam state). At the next step the graph
    is checked: the same step is run eagerly from a saved state and then from the graph, and the losses, reference
    statistics and parameter updates must agree up to rounding. If capture fails or the check does not pass, the
    run continues eagerly with a warning (the step is then taken eagerly, so the training is the same).
    """
    WARM = 3

    def __init__(self, core, P, opt, stats, enabled, device):
        self.core, self.P, self.opt, self.stats = core, P, opt, stats
        self.enabled, self.device = enabled, device
        self.graph = self.static = self.out = None
        self.mode = "eager"

    def __call__(self, step, xs):
        if not self.enabled:
            return self.core(*xs)
        if step < self.WARM:
            return self._side(xs)
        if self.graph is None:
            return self._capture(xs)
        for s, x in zip(self.static, xs):
            if s is not None:
                s.copy_(x)
        self.graph.replay()
        return self.out

    def _side(self, xs):
        if GRAPH_TEST[0] and torch.device(self.device).type != "cuda":
            return self.core(*xs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            out = self.core(*xs)
        torch.cuda.current_stream().wait_stream(s)
        return out

    def _state(self):
        ts = list(self.P.params.values()) + list(self.stats)
        for st in self.opt.state.values():
            ts += [v for v in st.values() if torch.is_tensor(v)]
        return ts

    def _capture(self, xs):
        state = self._state()
        snap = [v.detach().clone() for v in state]
        loss_e, lr_e = self.core(*xs)                                     # reference: the eager step
        after_e = [v.detach().clone() for v in self.P.params.values()] + [v.clone() for v in self.stats]
        with torch.no_grad():
            for v, s in zip(state, snap):
                v.copy_(s)
        self.static = [None if x is None else x.clone() for x in xs]
        try:
            self.graph, self.out = self._record()
            self.graph.replay()
            e_out, e_upd = self._check(snap, after_e, (loss_e, lr_e))
            ok = e_out < 1e-3 and e_upd < 0.2
            msg = f"outputs {e_out:.1e}, updates {e_upd:.1e}"
        except Exception as e:                                             # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {str(e)[:200]}"
        if ok:
            self.mode = "graph"
            return self.out
        print(f"  CUDA graph not used ({msg}); training continues eagerly", flush=True)
        self.graph, self.enabled, self.mode = None, False, "eager (graph failed)"
        with torch.no_grad():
            for v, s in zip(state, snap):
                v.copy_(s)
        self.opt.zero_grad(set_to_none=True)
        return self.core(*xs)

    def _record(self):
        if GRAPH_TEST[0] and torch.device(self.device).type != "cuda":
            return _EagerStandIn(self.core, self.static), None
        g = torch.cuda.CUDAGraph()
        self.opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()                   # the graph has its own memory pool: free the cached eager blocks
        with torch.cuda.graph(g):
            out = self.core(*self.static)
        return g, out

    @torch.no_grad()
    def _check(self, snap, after_e, out_e):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self.out is None:                                               # stand-in: outputs after replay
            self.out = self.graph.out
        n = len(self.P.params)
        cur = list(self.P.params.values()) + list(self.stats)
        rel = lambda a, b: float((a - b).norm() / b.norm().clamp(min=1e-12))   # noqa: E731
        e = max(rel(self.out[0], out_e[0]), rel(cur[n], after_e[n]), rel(cur[n + 1], after_e[n + 1]))
        if out_e[1].norm() > 0:
            e = max(e, rel(self.out[1], out_e[1]))
        de = torch.cat([(a - s).flatten() for a, s in zip(after_e[:n], snap[:n])])
        dg = torch.cat([(a - s).flatten() for a, s in zip(cur[:n], snap[:n])])
        # parameter updates: Adam turns the rounding noise of gradients that are zero in exact arithmetic (biases
        # before GroupNorm) into steps of size lr, so the updates are compared as a whole, not entry by entry
        return e, rel(dg, de)


class _EagerStandIn:
    """Tests only: plays the role of a captured graph by running the step on the fixed buffers."""

    def __init__(self, core, static):
        self.core, self.static, self.out = core, static, None

    def replay(self):
        o = self.core(*self.static)
        if self.out is None:
            self.out = tuple(v.clone() for v in o)
        else:
            for a, b in zip(self.out, o):
                a.copy_(b)


def LR_TAG():
    return "" if LR[0] == 1e-3 else f" lr{LR[0]:g}"


def ARCH_TAG():
    t = STEPS_TAG[0] + LR_TAG()
    if (ARCH["width"], ARCH["d"]) != (16, 8):
        t += f" w{ARCH['width']} d{ARCH['d']}"
    if ARCH["dilate"]:
        t += " dil"
    if ARCH["attn"]:
        t += f" attn{ARCH['attn']}"
    return t


def make_bank(dtd_root, size, n=4000, seed=0):
    """A pool of simulated anomalies exactly as DRAEM (Zavrtanik et al., 2021; gnrx/data/draem.py): Perlin masks with
    independent row and column scales 2^0 ... 2^5, rotated by U(-90, 90) degrees, threshold 0.5 (a mask may be
    empty: the crop then stays clean, as in DRAEM); DTD textures resized without antialiasing (cv2.resize) and
    changed by three distinct augmenters of DRAEM's list; the opacity beta ~ U(0, 0.8). A crop x gets
    x (1 - m) + m ((1 - beta) tex + beta x). The training draws from this pool (DRAEM draws a new one each time).
    Returns masks (n, H, W) bool, textures (n, 3, H, W) uint8, beta (n,). Before 2026-11-16: isotropic Perlin
    noise, rotations by multiples of 90 degrees, other texture augmentations, empty masks skipped."""
    import train_zero_baselines as TZ
    from gnrx.data.draem import draem_augment, draem_mask
    # textures of at most 256 px (DRAEM's size), enlarged for larger images (DTD at 768 px would need 10 GB)
    tsize = min(size, 256)
    dtd = TZ.load_dtd(Path(dtd_root), size=tsize, noise_fallback=os.environ.get("GNRX_NOISE_TEXTURES") == "1")
    g = torch.Generator().manual_seed(seed)
    M, T, Bt = [], [], []
    n = n if size <= 64 else (1500 if size <= 256 else 400)        # GPU memory at 256 px and above
    for _ in range(n):
        M.append(draem_mask(size, size, g))
        tex = draem_augment(dtd[int(torch.randint(len(dtd), (), generator=g))], g)
        if tsize < size:
            tex = torch.nn.functional.interpolate(tex[None].float(), size=(size, size), mode="bilinear",
                                                  align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
        T.append(tex)
        Bt.append(0.8 * float(torch.rand((), generator=g)))
    return torch.stack(M), torch.stack(T), torch.tensor(Bt)


def train_base_packed(pool, specs, steps, device, mae_family, lam_r=0.0, patch=8, ratio=0.4, inits=None,
                      batch=8, lam_tv=0.01, lam_area=1.0, rho=0.10, levels=3, term="cond", use_ux=True,
                      res_head=False, robust=0.0, synthetic=False):
    """synthetic=True (0% labels): half of each batch gets simulated anomalies (SYN["bank"]) and is trained like
    labeled crops with their masks; the other half only updates the reference, as unlabeled crops.
    specs: list of (material, seed, fraction). Returns the trained GNRXBase / GNRXBaseG models (eval), the L_R history,
    and the first-layer low-pass shares before and after training, one entry per spec."""
    c, H, W = pool.X.shape[1:]
    N, G = H * W, len(specs)
    wraps, IDX, MASKS, nls = [], [], [], set()
    for g, (mat, seed, frac) in enumerate(specs):
        n = pool_len(pool, mat)
        w, L_idx, U_idx, gen, mgen = setup_base(c, n, seed, frac, device, mae_family,
                                               None if inits is None else inits[g], levels, term, use_ux,
                                               res_head)
        nl = batch // 2 if synthetic else nl_of(len(L_idx), len(U_idx), batch)
        if synthetic:                              # the "labeled" half is drawn from all crops
            L_idx = U_idx
        nls.add(nl)
        rows = []
        for _ in range(steps):                     # the batch sequence of the separate script
            parts = []
            if nl:
                parts.append(L_idx[torch.randint(len(L_idx), (nl,), generator=gen)])
            if batch - nl:
                parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
            rows.append(torch.cat(parts))
        IDX.append(torch.stack(rows) + pool.off[mat])
        if lam_r > 0:
            gh, gw = H // patch, W // patch
            MASKS.append(torch.stack([torch.rand(batch, 1, gh, gw, generator=mgen, device=mgen.device) < ratio
                                      for _ in range(steps)]).to(device))
        wraps.append(w)
    if len(nls) != 1:
        raise ValueError("a pack needs the same labeled share of the batch in every model")
    nl = nls.pop()
    IDX = torch.stack(IDX, 1).to(pool.idx_device)  # (steps, G, batch); CPU pool: indices stay on the CPU
    if synthetic:                                  # bank entries per model and step, and the material statistics
        Mb, Tb, Bb = (t.to(device) for t in SYN["bank"])
        SIDX = torch.stack([torch.randint(len(Mb), (steps, nl), generator=torch.Generator().manual_seed(1000 + s_))
                            for _, s_, _ in specs], 1).to(device)                       # (steps, G, nl)
        st_m = torch.stack([SYN["stats"][m_][0] for m_, _, _ in specs]).to(device).view(G, 1, c, 1, 1)
        st_s = torch.stack([SYN["stats"][m_][1] for m_, _, _ in specs]).to(device).view(G, 1, c, 1, 1)
    MASKS = torch.stack(MASKS, 1) if MASKS else None
    lp0 = [AE.lowpass_share(w.m) for w in wraps]
    P = Packed(wraps)
    m0 = wraps[0].m
    df, mom, ridge = m0.df, m0.momentum, m0.ridge
    D = c + df
    eye = torch.eye(D, device=device)
    with torch.no_grad():                          # in-crop RX of every training crop, fixed
        bu = max(1, int(50 * (64 / H) ** 2))     # crops per chunk by resolution
        UX = torch.cat([TC.in_crop_rx(pool.take(torch.arange(i, min(i + bu, len(pool.X)))), m0.pixel_ridge)
                        .to("cpu" if getattr(pool, "cpu", False) else device) for i in range(0, len(pool.X), bu)])
        mlp_in = getattr(m0, "mlp_in", None)
        MS = None
        if mlp_in is not None and "ms" in mlp_in:  # the local-window input RX terms of the MLP head, fixed
            MS = torch.cat([TC.local_rx_terms(pool.take(torch.arange(i, min(i + bu, len(pool.X)))), m0.pixel_ridge)
                            .to("cpu" if getattr(pool, "cpu", False) else device) for i in range(0, len(pool.X), bu)])
    mu = torch.zeros(G, D, device=device)
    C = torch.zeros(G, D, D, device=device)
    ready = inits is not None                      # a pretrained model brings its reference statistics
    if ready:
        mu = torch.stack([w.m.mu for w in wraps]).to(device)
        C = torch.stack([w.m.C for w in wraps]).to(device)
    fails = torch.zeros((), dtype=torch.long, device=device)   # failed factorizations (checked once at the end)
    scal = [P[k] for k in SCALARS]
    # the graph pays where the GPU waits for the CPU: small crops (the packed ones); a large crop is compute-bound,
    # and a graph would keep a second copy of its activations
    use_graph = (GRAPH[0] and torch.device(device).type == "cuda" and term == "cond" and not TC.LEGACY[0]
                 and (nl > 0 or lam_r > 0) and steps > StepGraph.WARM + 1 and max(H, W) < PACK_MAX_SIDE) \
        or GRAPH_TEST[0]
    opt = adam([{"params": [v for k, v in P.params.items() if k not in SCALARS], "lr": LR[0]},
                {"params": scal, "lr": 1e-2}], device, capturable=use_graph)
    is_lab = (torch.arange(batch, device=device) < nl)[None, :, None]
    enc_keys = [k for k in P.params if k.startswith("m.")]
    hist = [[] for _ in range(G)]

    def phi(x, f):
        return torch.cat([x, f], 2).flatten(3).transpose(2, 3)          # (G, B, N, D)

    def ref_stats(Phi, w):
        f, ww = Phi.reshape(G, -1, D), w.reshape(G, -1)
        ww = ww / ww.sum(1, keepdim=True)
        m_ = torch.einsum("gn,gnd->gd", ww, f)
        Zc = f - m_[:, None]
        return m_, (Zc * ww[..., None]).transpose(1, 2) @ Zc

    def prep(step):
        """The inputs of one step (eager): batch, augmentation, simulated anomalies, reconstruction masks."""
        idx = IDX[step].reshape(-1)
        x = pool.take(idx).view(G, batch, c, H, W)
        y = pool.take(idx, "Y").view(G, batch, N)
        if use_ux:
            ux = (pool.to_device(UX[idx.to(UX.device)]) if UX.device.type == "cpu" and torch.device(device).type == "cuda"
                  else UX[idx.to(UX.device)].to(device)).view(G, batch, N)
        else:
            ux = torch.zeros(G, batch, N, device=device)
        if ROBUST_OPTS["aug"] and nl:              # same flip / 90-degree rotation of the crops, masks, and u_x
            k = int(AUGK[step])
            x = dihedral(x, k)
            y = dihedral(y.view(G, batch, H, W), k).reshape(G, batch, N)
            ux = dihedral(ux.view(G, batch, H, W), k).reshape(G, batch, N)
        x0 = x
        if synthetic:                              # DRAEM blend in the standardized space of each material
            si = SIDX[step]
            mk_ = Mb[si].to(x.dtype)[:, :, None]                               # (G, nl, 1, H, W)
            tex = (Tb[si].to(x.dtype) / 255.0 - st_m) / st_s
            beta = Bb[si].to(x.dtype).view(G, nl, 1, 1, 1)
            xs = x[:, :nl] * (1 - mk_) + mk_ * ((1 - beta) * tex + beta * x[:, :nl])
            x = torch.cat([xs, x[:, nl:]], 1)
            y = torch.cat([mk_.reshape(G, nl, N), y[:, nl:] * 0], 1)            # no real labels at 0%
            with torch.no_grad():
                uxs = TC.in_crop_rx(xs.reshape(G * nl, c, H, W), m0.pixel_ridge).view(G, nl, N)
            ux = torch.cat([uxs, ux[:, nl:]], 1) if use_ux else ux
        mk = None
        if lam_r > 0:
            mk = F.interpolate(MASKS[step].reshape(G * batch, 1, *MASKS.shape[-2:]).float(), size=(H, W),
                               mode="nearest").view(G, batch, 1, H, W)
        ms = None
        if MS is not None:
            ms = MS[idx.to(MS.device)].to(device).view(G, batch, -1, H, W)
            if ROBUST_OPTS["aug"] and nl:
                ms = dihedral(ms, int(AUGK[step]))
            if synthetic:
                raise SystemExit("the 'ms' terms of the MLP head are not implemented for simulated anomalies")
        return x, x0, y, ux, mk, ms

    need_joint = robust > 0 or ROBUST_OPTS["crop"] > 0
    trains = nl > 0 or lam_r > 0                   # otherwise only the reference statistics are updated

    def core(x, x0, y, ux, mk, ms=None):
        """One training step on prepared inputs: scores, reference update (mu, C in place), losses, backward,
        clipping, Adam, clamps. Returns the loss and the reconstruction loss per model. No host sync on the
        default path, so it can be captured as a CUDA graph."""
        with torch.set_grad_enabled(nl > 0):
            Phi = phi(x, P.call("features", x, enc_keys))
            Cr = C + ridge * C.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye
            if term == "cond" and not TC.LEGACY[0]:
                # direct Schur form (gnrx/fastmath.py): u_fx = |G z + g|^2 / d_f, the same value as the difference of
                # the two distances below, without host syncs; the joint distance only where it is needed
                Gm, gv = schur_map(Cr, mu, c, fails)                            # (G, df, D), (G, df)
                r = Phi @ Gm.transpose(1, 2)[:, None] + gv[:, None, None]        # (G, B, N, df)
                u_fx = (r * r).sum(-1) / df
                if need_joint:                          # u_ref(z) = u_ref(x) + d_f u_fx
                    Zx = Phi[..., :c] - mu[:, None, None, :c]
                    u_joint = ((Zx @ spd_inverse(Cr[:, :c, :c], fails)[:, None]) * Zx).sum(-1) + df * u_fx
            else:
                Z = Phi - mu[:, None, None]
                u_joint = ((Z @ stacked_chol_inverse(Cr)[:, None]) * Z).sum(-1)
                Zx = Z[..., :c]
                u_xref = ((Zx @ stacked_chol_inverse(Cr[:, :c, :c])[:, None]) * Zx).sum(-1)
                u_fx = TC.feature_term(term, u_joint, u_xref, Z, Cr, c, df)
            logit = (torch.exp(P["m.a0"])[:, None, None] * torch.log1p(ux)
                     + P["m.b"][:, None, None] * (torch.log1p(u_fx) - math.log(2.0)) - P["m.t"][:, None, None])
            if res_head:                           # residual pointwise head on the features, starts at zero
                logit = (logit + torch.einsum("gbnd,gd->gbn", Phi[..., c:], P["m.head.weight"].view(G, df))
                         + P["m.head.bias"].view(G, 1, 1))
            if mlp_in is not None:                 # MLP head on [f, log1p(u_x), RX terms] (b fixed at 0)
                terms = [torch.log1p(ux)[..., None] - math.log(2.0)]
                for n_ in mlp_in:
                    if n_ == "ufx":
                        terms.append(torch.log1p(u_fx)[..., None] - math.log(2.0))
                    elif n_ == "uf":
                        Zf = Phi[..., c:] - mu[:, None, None, c:]
                        u_f = ((Zf @ spd_inverse(Cr[:, c:, c:], fails)[:, None]) * Zf).sum(-1) / df
                        terms.append(torch.log1p(u_f)[..., None] - math.log(2.0))
                    elif n_ == "ms":
                        terms.append(ms.flatten(3).transpose(2, 3))
                inp = torch.cat([Phi[..., c:]] + terms, -1)                        # (G, B, N, df + k)
                W1, b1 = P["m.mlp1.weight"].flatten(2), P["m.mlp1.bias"]           # (G, h, df + k), (G, h)
                hid = F.gelu(torch.einsum("gbni,ghi->gbnh", inp, W1) + b1[:, None, None])
                logit = (logit + torch.einsum("gbnh,gh->gbn", hid, P["m.mlp2.weight"].flatten(1))
                         + P["m.mlp2.bias"].view(G, 1, 1))
        # robust reference: Huber weights on the joint distance, so likely anomalies in unlabeled crops hardly
        # enter the reference statistics or the reconstruction loss (no labels, no clean data needed)
        hub = ((robust * D) / u_joint.detach().clamp(min=1e-6)).clamp(max=1.0) if robust > 0 else None
        if ROBUST_OPTS["crop"] > 0:                # crop-level self-cleaning: the crops of the batch with the
            with torch.no_grad():                  # highest 99th-percentile distance are left out (weight 0.02)
                top = torch.quantile(u_joint.detach().float(), 0.99, dim=2)            # (G, B)
                thr = torch.quantile(top, ROBUST_OPTS["crop"], dim=1, keepdim=True)
                cw = torch.where(top <= thr, 1.0, 0.02)[..., None].expand_as(u_joint)
                hub = cw if hub is None else hub * cw
        hub_ref = hub if ROBUST_OPTS["on"] in ("both", "ref") else None
        hub_rec = hub if ROBUST_OPTS["on"] in ("both", "recon") else None
        with torch.no_grad():
            w = torch.where(is_lab, 1.0 - y, (1.0 - torch.sigmoid(logit)) * (1.0 if hub_ref is None else hub_ref)).clamp(min=0.02)
            mb, Cb = ref_stats(Phi.detach(), w)
            mu.lerp_(mb, mom); C.lerp_(Cb, mom)    # in place (the same values as mu = mu.lerp(...))
        loss = torch.zeros(G, device=device)
        if nl:
            log_P = F.logsigmoid(logit[:, :nl]).reshape(G * nl, H, W)
            Pp = log_P.exp()
            per = (pixel_loss(log_P, y[:, :nl].reshape(G * nl, H, W)) + lam_tv * tv2d(Pp)
                   + lam_area * F.relu(Pp.flatten(1).mean(1) - rho))
            loss = loss + per.view(G, nl).mean(1)
        lr_ = torch.zeros(G, device=device)
        if lam_r > 0:
            xr = P.call("recon", x * (1.0 - mk))
            if hub_rec is not None:
                mk = mk * hub_rec.view(G, batch, 1, H, W)
            # simulated anomalies: reconstruct the original crop x0
            lr_ = (((xr - x0) ** 2) * mk).sum((1, 2, 3, 4)) / (mk.sum((1, 2, 3, 4)) * c).clamp(min=1.0)
            loss = loss + lam_r * lr_
        if trains:
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            P.clip_(1.0); opt.step()
            with torch.no_grad():
                P["m.a0"].clamp_(min=-3.0); P["m.b"].clamp_(min=0.0, max=FIXED_B[0])
        return loss.detach(), lr_.detach()

    lib0 = None
    if use_graph and torch.device(device).type == "cuda":    # cuSOLVER for the small factorizations: MAGMA would
        lib0 = torch.backends.cuda.preferred_linalg_library()  # call the host inside the graph (the same values
        torch.backends.cuda.preferred_linalg_library("cusolver")  # up to rounding, in float64)
    runner = StepGraph(core, P, opt, (mu, C), use_graph, device)
    for step in range(steps):
        xs = prep(step)
        if step == 0 and not ready:                # start the reference (unlabeled weight 1)
            with torch.no_grad():
                Phi0 = phi(xs[0], P.call("features", xs[0], enc_keys))
                m_, C_ = ref_stats(Phi0, torch.where(is_lab, 1.0 - xs[2], torch.ones_like(xs[2])).clamp(min=0.02))
                mu.copy_(m_); C.copy_(C_)
        _, lr_ = runner(step, xs)
        if step % 100 == 0:
            for g, v in enumerate(lr_.tolist()):
                hist[g].append([round(v, 4), 0.0])
    LAST_STEP_MODE[0] = runner.mode
    if lib0 is not None:
        torch.backends.cuda.preferred_linalg_library(lib0)
    P.unpack(wraps)
    if int(fails):                                 # one host sync per run
        print(f"  warning: {int(fails)} covariance factorizations needed a larger ridge "
              f"({int(fails) // 1000} failed even with it)", flush=True)
    models = []
    for g, w in enumerate(wraps):
        m = w.m
        with torch.no_grad():
            m.mu.copy_(mu[g]); m.C.copy_(C[g]); m.ready.fill_(True)
        models.append(m.eval())
    return models, hist, lp0, [AE.lowpass_share(m) for m in models]


def pool_len(pool, mat):
    offs = sorted(pool.off.values()) + [len(pool.X)]
    o = pool.off[mat]
    return offs[offs.index(o) + 1] - o


# ----------------------------------------------------------------------------------------------- PW and U-Net
def train_fair_packed(pool, kind, specs, steps, device, batch=8, lam_tv=0.01, lam_area=1.0, rho=0.10):
    """As train_fair.train for PW and UN (fraction > 0)."""
    c, H, W = pool.X.shape[1:]
    G = len(specs)
    wraps, IDX = [], []
    for mat, seed, frac in specs:
        n = pool_len(pool, mat)
        torch.manual_seed(seed)
        keep = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))[:round(frac * n)]
        m = TF.build(kind, c, ARCH["width"])
        gen = torch.Generator().manual_seed(seed)
        IDX.append(keep[torch.stack([torch.randint(len(keep), (batch,), generator=gen) for _ in range(steps)])]
                   + pool.off[mat])
        wraps.append(Out0(m).to(device))
    IDX = torch.stack(IDX, 1).to(pool.idx_device)
    P = Packed(wraps)
    if kind == "PWRX":      # the two scalars of the in-crop RX term with learning rate 1e-2, as in CN-RX
        sc = [k for k in P.params if k in ("m.a0", "m.t")]
        opt = adam([{"params": [v for k, v in P.params.items() if k not in sc], "lr": LR[0]},
                    {"params": [P.params[k] for k in sc], "lr": 1e-2}], device)
    else:
        opt = adam(P.param_list(), device, lr=LR[0])
    for step in range(steps):
        idx = IDX[step].reshape(-1)
        x = pool.take(idx).view(G, batch, c, H, W)
        y = pool.take(idx, "Y").view(G * batch, H, W)
        if ROBUST_OPTS["aug"]:
            k = int(AUGK[step])
            x, y = dihedral(x, k), dihedral(y, k)
        logit = P.call("forward", x).reshape(G * batch, H, W)
        log_P = F.logsigmoid(logit)
        Pp = log_P.exp()
        loss = (pixel_loss(log_P, y) + lam_tv * tv2d(Pp) + lam_area * F.relu(Pp.flatten(1).mean(1) - rho))
        loss = loss.view(G, batch).mean(1)
        if step % 100 == 0 and not bool(torch.isfinite(loss).all()):
            raise FloatingPointError("non-finite loss (the separate script would skip this update)")
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        P.clip_(1.0); opt.step()
    P.unpack(wraps)
    return [w.m.eval() for w in wraps]


# ----------------------------------------------------------------------------------------------- results
VARIANTS = {"cond": ("cond", True, False), "feat": ("feat", True, False), "joint": ("joint", True, False),
            "noux": ("cond", False, False), "res": ("cond", True, True),
            "res_noux": ("cond", False, True),  # residual head without the in-crop RX term
            "rxp": ("cond", True, True),       # rxp: in-crop RX + residual head only (b fixed at 0)
            "head": ("cond", False, True),     # no RX at all: the encoder and its linear head only (b fixed at 0)
            # MLP head instead of the linear residual head (b fixed at 0; the MLP gets the terms as inputs):
            "mlp_x": ("cond", True, False), "mlp_cond": ("cond", True, False), "mlp_feat": ("cond", True, False),
            "mlp_cond_ms": ("cond", True, False), "mlp_x_ms": ("cond", True, False)}
MLP_VARIANTS = {"mlp_x": (), "mlp_cond": ("ufx",), "mlp_feat": ("uf",), "mlp_cond_ms": ("ufx", "ms"),
                "mlp_x_ms": ("ms",)}
VARIANT_TAGS = {"cond": "", "feat": " features-only", "joint": " joint", "noux": " no in-crop RX",
                "res": " residual head", "res_noux": " residual head no in-crop RX", "head": " head only (no RX)", "rxp": " RX + pointwise head", "mlp_x": " MLP head [x]",
                "mlp_cond": " MLP head [x, f|x]", "mlp_feat": " MLP head [x, f]", "mlp_cond_ms": " MLP head [x, f|x, ms]",
                "mlp_x_ms": " MLP head [x, ms]"}
FIXED_B = [float("inf")]        # upper bound of b; 0 for --variant rxp


ROBUST_OPTS = {"on": "both", "crop": 0.0, "aug": False}   # set from the command line in main()


def result_name(kind, frac, patch, ratio, pretrain_steps, clean=False, variant="cond", robust=0.0, levels=3):
    rob = " robust" if robust > 0 else ""
    if robust > 0 and (robust != 2 or ROBUST_OPTS["on"] != "both"):
        rob = f" robust{robust:g}-{ROBUST_OPTS['on']}"
    if ROBUST_OPTS["crop"] > 0:
        rob += f" cropclean{ROBUST_OPTS['crop']:g}"
    lv = f"({levels} levels)"
    if kind == "base":
        return f"CN-RX {lv}{ARCH_TAG()}{VARIANT_TAGS[variant]}{rob}{AUG_TAG()} {frac:.0%}"
    if kind in ("PW", "UN", "PWRX"):
        wtag = "" if ARCH["width"] == 16 else f" w{ARCH['width']}"                   # matched sizes (--width)
        return f"{TF.NAMES[kind]}{wtag}{LR_TAG()}{AUG_TAG()} {frac:.0%}"
    tag = "" if (patch, ratio) == (8, 0.4) else f" p{patch} r{ratio:g}"
    if kind == "mae":
        return f"CN-RX+MAE 1 G 0{tag}{' clean' if clean else ''}{rob} {lv}{ARCH_TAG()} 0%"
    if kind == "syn":
        rec = f" + recon{tag}" if SYN.get("recon") else ""
        return f"CN-RX+SYN{rec}{' clean' if clean else ''}{rob} {lv}{ARCH_TAG()} 0%"
    return f"CN-RX+MAE 0 G 0{tag} pre{pretrain_steps} (3 levels) {frac:.0%}"


PACK_MAX_SIDE = 256                                            # crops of this side or more: one model per pass


def crop_side(folder):
    """Side of the training crops of a set, read without loading the images (memory-mapped)."""
    return int(torch.load(Path(folder) / "train.pt", mmap=True, weights_only=False)["X"].shape[-1])


def load_train(folder):
    """load_set(folder, "Train"); with GNRX_POOL_CPU=1 standardized in chunks into float16 (large images: the float32
    copies of load_set would need several times the memory)."""
    if os.environ.get("GNRX_POOL_CPU") != "1":
        return load_set(folder, "Train")
    d = torch.load(Path(folder) / "train.pt", weights_only=False)
    X, m, sd = d["X"], d["train_mean"].view(1, -1, 1, 1), d["train_std"].view(1, -1, 1, 1)
    out = torch.empty(X.shape, dtype=torch.float16)
    for k in range(0, len(X), 50):
        out[k:k + 50] = ((X[k:k + 50].float() - m) / sd).half()
    return out, d["Y"], d["K"]


def evaluate(kind, m, mat, seed, frac, a, sets, t_train, hist=None, lp=None):
    Xt, Yt, Kt = load_set(sets / mat, "Test")
    if CROP_STD[0]:
        Xt = crop_standardize(Xt)
    if kind in ("base", "syn"):
        s, t_inf = TC.predict(m, Xt, a.device)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {"AUPRC": auprc(s, Yt), "AUROC": auroc(s, Yt), "per kind": per_kind(s, Yt, Kt), "parameters": n,
                "steps": a.steps, "epochs": a.epochs or None, "train seconds": t_train, "inference ms per crop": 1000 * t_inf,
                "a": float(torch.exp(m.a0).detach()), "b": float(m.b.detach())}, Yt
    if kind in ("PW", "UN", "PWRX"):
        s = TF.predict(m, Xt, a.device)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {"AUPRC": auprc(s, Yt), "AUROC": auroc(s, Yt), "per kind": per_kind(s, Yt, Kt), "parameters": n,
                "steps": a.steps, "epochs": a.epochs or None, "skipped updates": 0, "train seconds": t_train, "score": "logit"}, Yt
    Xv, Yv, _ = load_set(sets / mat, "Validation")
    lam_r = 1.0 if kind == "mae" else 0.0
    s, s_sum, s_eq, t_inf = TG.predict(m, Xt, a.device)
    sv, sv_sum, sv_eq, _ = TG.predict(m, Xv, a.device)
    s_dw, sv_dw = AE.predict_dimw(m, Xt, a.device), AE.predict_dimw(m, Xv, a.device)
    diag = TG.diagnostics(m, Xt, Yt, a.device)
    r = {"AUPRC logit": auprc(s, Yt), "AUPRC sum": auprc(s_sum, Yt), "AUPRC equal": auprc(s_eq, Yt),
         "validation AUPRC logit": auprc(sv, Yv), "validation AUPRC sum": auprc(sv_sum, Yv),
         "validation AUPRC equal": auprc(sv_eq, Yv),
         "AUPRC dimw": auprc(s_dw, Yt), "validation AUPRC dimw": auprc(sv_dw, Yv),
         "per kind dimw": per_kind(s_dw, Yt, Kt),
         "per kind logit": per_kind(s, Yt, Kt), "per kind equal": per_kind(s_eq, Yt, Kt),
         "lam_r": lam_r, "lam_g": 0.0, "patch": a.patch, "ratio": a.ratio, "fraction": frac,
         "steps": a.steps, "epochs": a.epochs or None, "train seconds": t_train, "inference ms per crop": 1000 * t_inf,
         "device": a.device, "a": float(torch.exp(m.a0.detach())), "b": float(m.b.detach()),
         "low-pass share first layer (init, trained)": list(lp), "history [L_R, L_G]": hist, **diag}
    r["AUPRC"] = r["AUPRC equal"] if frac == 0 else r["AUPRC logit"]
    r["validation AUPRC"] = r["validation AUPRC equal"] if frac == 0 else r["validation AUPRC logit"]
    r["AUPRC logit (= RX)" if frac == 0 else "AUPRC logit"] = r.pop("AUPRC logit")
    return r, Yt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["base", "PW", "UN", "PWRX", "mae", "pre", "syn"],
                    help="syn: 0%% labels, trained with the simulated anomalies of DRAEM (DTD textures, --dtd); "
                         "with --syn-recon also with the masked-reconstruction loss")
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--fraction", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="training length in epochs (replaces --steps when > 0): one epoch is one pass over the "
                         "training crops of the material (all of them, or the clean ones with --clean), the same unit "
                         "as train_gnrx.py --epochs, so every label fraction trains the same number of steps")
    ap.add_argument("--pretrain-steps", type=int, default=3000)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--ratio", type=float, default=0.6)
    ap.add_argument("--pack", type=int, default=36, help="models per pass (always 1 for crops of 256 pixels or more)")
    ap.add_argument("--batch", type=int, default=8, help="crops per model and step (2 for 256 x 256 images)")
    ap.add_argument("--clean", action="store_true",
                    help="with --kind mae: train only on the training crops without anomaly pixels (one-class setting "
                         "of PaDiM and DRAEM). Results are named '... clean ...'")
    ap.add_argument("--fill-weights", action="store_true",
                    help="also retrain finished models that have no saved weights (same seed). Their reported result "
                         "is kept, the weights and the AUPRC of the rerun are added to it")
    ap.add_argument("--variant", choices=list(VARIANTS), default="cond",
                    help="ablation of CN-RX (--kind base): cond = CN-RX; feat = feature term not conditioned on the "
                         "pixels; joint = one Mahalanobis distance of pixels and features; noux = no in-crop RX term; res = CN-RX+P "
                         "(residual pointwise head); rxp = in-crop RX + pointwise head only (no feature distance, b = 0)")
    ap.add_argument("--robust", type=float, default=0.0,
                    help="robust reference with Huber weights min(1, k / d) on the normalized joint distance d (mean "
                         "about 1 on the background); e.g. 2. 0 = off (the default, as in the paper's runs)")
    ap.add_argument("--robust-on", choices=["both", "ref", "recon"], default="both",
                    help="where the robust weights act: reference statistics, reconstruction loss, or both")
    ap.add_argument("--robust-crop", type=float, default=0.0,
                    help="crop-level self-cleaning: keep the crops of each batch up to this quantile of their "
                         "99th-percentile joint distance (e.g. 0.5), leave out the others. 0 = off")
    ap.add_argument("--augment", action="store_true", help="kept for old command lines; augmentation is the default")
    ap.add_argument("--no-augment", action="store_true",
                    help="no random flip / 90-degree rotation of the labeled training crops (the default augments "
                         "them for CN-RX, PW, U-Net, and --kind syn). Results are named '... noaug ...'")
    ap.add_argument("--crop-std", action="store_true",
                    help="standardize every crop per channel with its own mean and std (training and test; "
                         "--kind base, PW, UN): unaffected by per-channel gain and offset")
    ap.add_argument("--width", type=int, default=16, help="channels of the first encoder level (doubled per level)")
    ap.add_argument("--d", type=int, default=8, help="feature channels per level")
    ap.add_argument("--dilate", action="store_true", help="dilation 2 in the last encoder level")
    ap.add_argument("--attn", type=int, default=0, help="global-context (attention) blocks after the last level")
    ap.add_argument("--dtd", default="../Data/External/DTD", help="DTD folder (--kind syn), as for DRAEM")
    ap.add_argument("--syn-recon", action="store_true", help="--kind syn: add the masked-reconstruction loss")
    ap.add_argument("--levels", type=int, default=3, help="encoder levels of CN-RX (PW has 4)")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate of the encoder (CN-RX; the scalars keep "
                    "1e-2) or of the whole network (PW, U-Net). Not 1e-3: the names carry ' lr<value>'")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from gnrx.gpu import limit_gpu_memory
    limit_gpu_memory(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    if torch.device(a.device).type == "cuda":
        # fastest convolution kernels for the fixed batch shapes, unless repeatable training is asked for
        torch.backends.cudnn.benchmark = os.environ.get("GNRX_DETERMINISTIC") != "1"
    if a.kind == "mae":
        a.fraction = 0.0
    if a.kind in ("base", "PW", "UN", "PWRX", "pre") and a.fraction <= 0:
        raise SystemExit("this kind needs --fraction > 0")
    sets = Path(a.sets)
    mats = [m for m in MATERIALS if (sets / m / "train.pt").exists()] if a.materials == ["all"] else a.materials
    if a.clean and a.kind not in ("mae", "syn"):
        raise SystemExit("--clean is the one-class setting of the 0% head (--kind mae)")
    if a.variant != "cond" and a.kind != "base":
        raise SystemExit("--variant is an ablation of CN-RX with labels (--kind base)")
    if a.robust > 0 and a.kind not in ("base", "mae"):
        raise SystemExit("--robust is for --kind base or mae")
    ROBUST_OPTS.update(on=a.robust_on, crop=a.robust_crop, aug=not a.no_augment)
    if a.crop_std and a.kind not in ("base", "PW", "UN", "PWRX"):
        raise SystemExit("--crop-std is for the labeled models (--kind base, PW, UN)")
    if a.crop_std and os.environ.get("GNRX_POOL_CPU") == "1":
        raise SystemExit("--crop-std is not supported with GNRX_POOL_CPU=1 (large images)")
    CROP_STD[0] = a.crop_std
    ARCH.update(width=a.width, d=a.d, dilate=a.dilate, attn=a.attn)
    LR[0] = a.lr
    STEPS_TAG[0] = (f" {a.epochs:g} epochs" if a.epochs else f" {a.steps} steps" if a.steps != 3000 else "") \
        if a.kind in ("base", "mae", "syn") else ""
    SYN["recon"] = a.syn_recon
    if a.levels != 3 and a.kind not in ("base", "mae", "syn"):
        raise SystemExit("--levels is for --kind base, mae or syn")
    name = result_name(a.kind, a.fraction, a.patch, a.ratio, a.pretrain_steps, a.clean, a.variant, a.robust,
                       a.levels)
    todo = []
    for seed in a.seeds:
        for mat in mats:
            path = Path(a.out) / mat / f"results_s{seed}.json"
            done = path.exists() and name in json.loads(path.read_text())
            if done and not (a.fill_weights and not weight_path(a.out, mat, name, seed).exists()):
                continue
            todo.append((mat, seed, a.fraction))
    print(f"{name}: {len(todo)} models to train", flush=True)
    if todo and a.pack > 1 and crop_side(sets / todo[0][0]) >= PACK_MAX_SIDE:
        print(f"  crops of {crop_side(sets / todo[0][0])} pixels: one model per pass (no packing)", flush=True)
        a.pack = 1
    for i in range(0, len(todo), a.pack):
        specs = todo[i:i + a.pack]
        data = {}
        for mat in dict.fromkeys(m for m, _, _ in specs):
            X, Y, _ = load_train(sets / mat)
            if CROP_STD[0]:
                X = crop_standardize(X)
            if a.clean:                                  # one-class setting: training crops without anomalies
                keep = Y.flatten(1).sum(1) == 0
                X, Y = X[keep], Y[keep]
            data[mat] = (X, Y)
            if a.kind == "syn":                          # channel statistics, to blend the textures in 0-1 space
                d_ = torch.load(sets / mat / "train.pt", weights_only=False)
                SYN["stats"][mat] = (d_["train_mean"].float(), d_["train_std"].float())
        if a.kind == "syn" and SYN["bank"] is None:
            SYN["bank"] = make_bank(a.dtd, int(next(iter(data.values()))[0].shape[-1]))
        if a.epochs:                                     # the steps of this pack from its training set size
            sizes = {len(X_) for X_, _ in data.values()}
            if len(sizes) != 1:
                raise SystemExit("--epochs: the materials of a pack need training sets of one size (use --pack 1)")
            a.steps = max(1, round(a.epochs * sizes.pop() / a.batch))
        pool = Pool(data, a.device)
        run_pack(a, pool, specs, sets, name)


def train_pack(a, pool, specs):
    hist = lp0 = lp1 = None
    if a.kind == "base":
        term, use_ux, res = VARIANTS[a.variant]
        FIXED_B[0] = 0.0 if a.variant in ("rxp", "head") or a.variant in MLP_VARIANTS else float("inf")
        MLP_IN[0] = MLP_VARIANTS.get(a.variant)
        models, _, _, _ = train_base_packed(pool, specs, a.steps, a.device, False, batch=a.batch, term=term,
                                            use_ux=use_ux, res_head=res, robust=a.robust, levels=a.levels)
    elif a.kind in ("PW", "UN", "PWRX"):
        models = train_fair_packed(pool, a.kind, specs, a.steps, a.device, batch=a.batch)
    elif a.kind == "syn":
        rec = SYN.get("recon", False)
        models, _, _, _ = train_base_packed(pool, specs, a.steps, a.device, rec, 1.0 if rec else 0.0, a.patch,
                                            a.ratio, batch=a.batch, robust=a.robust, levels=a.levels,
                                            res_head=True, synthetic=True)
    elif a.kind == "mae":
        models, hist, lp0, lp1 = train_base_packed(pool, specs, a.steps, a.device, True, 1.0, a.patch, a.ratio,
                                                   batch=a.batch, robust=a.robust, levels=a.levels)
    else:
        pre = [(m, s, 0.0) for m, s, _ in specs]
        inits, _, _, _ = train_base_packed(pool, pre, a.pretrain_steps, a.device, True, 1.0, a.patch, a.ratio,
                                          batch=a.batch)
        models, hist, lp0, lp1 = train_base_packed(pool, specs, a.steps, a.device, True, 0.0, a.patch, a.ratio,
                                                   inits=inits)
    return models, hist, lp0, lp1


def run_pack(a, pool, specs, sets, name):
    """Train one pack and write its results. If the GPU runs out of memory, the pack is split in two."""
    t0 = time.time()
    oom = False
    try:
        models, hist, lp0, lp1 = train_pack(a, pool, specs)
    except torch.cuda.OutOfMemoryError:
        if len(specs) == 1:
            raise
        oom = True                                   # split outside the except block: the traceback would keep
    if oom:                                          # the failed attempt's tensors alive
        import gc
        gc.collect(); torch.cuda.empty_cache()
        h = len(specs) // 2
        print(f"out of GPU memory with {len(specs)} models, splitting into {h} and {len(specs) - h}", flush=True)
        run_pack(a, pool, specs[:h], sets, name)
        run_pack(a, pool, specs[h:], sets, name)
        return
    t_train = (time.time() - t0) / len(specs)
    for g, (mat, seed, frac) in enumerate(specs):
        r, Yt = evaluate(a.kind, models[g], mat, seed, frac, a, sets, t_train,
                         None if hist is None else hist[g], None if lp0 is None else (lp0[g], lp1[g]))
        r["packed models"] = len(specs)
        r["batch"] = a.batch
        out = Path(a.out) / mat
        out.mkdir(parents=True, exist_ok=True)
        m = models[g]
        if a.kind in ("PW", "UN", "PWRX"):
            wp = save_weights(weight_path(a.out, mat, name, seed), a.kind,
                              {"in_channels": int(pool.X.shape[1]), "width": ARCH["width"]}, {"model": m},
                              {"crop_std": True} if CROP_STD[0] else None)
        else:
            wp = save_weights(weight_path(a.out, mat, name, seed), "GNRXBase",
                              {"in_channels": m.c, "levels": len(m.blocks), "term": m.term, "use_ux": m.use_ux,
                               "res_head": m.res_head, "width": m.width, "d": m.d, "dilate": m.dilate,
                               "attn": m.n_attn, "mlp_in": m.mlp_in},
                              {"model": m}, {"crop_std": True} if CROP_STD[0] else None)
        path = out / f"results_s{seed}.json"
        old = json.loads(path.read_text()).get(name) if path.exists() else None
        if isinstance(old, dict) and "AUPRC" in old:     # --fill-weights: keep the reported result, add the weights
            old.update({"weights": str(wp.relative_to(a.out)), "weights rerun AUPRC": r["AUPRC"]})
            r = old
        else:
            r["weights"] = str(wp.relative_to(a.out))
        write_result(path, name, r, float(Yt.float().mean()))
        print(f"{mat} s{seed} {name}: AUPRC {r['AUPRC']:.3f} ({t_train:.1f} s per model, {len(specs)} packed)"
              + (f", weights rerun AUPRC {r['weights rerun AUPRC']:.3f}" if "weights rerun AUPRC" in r else ""),
              flush=True)


if __name__ == "__main__":
    main()
