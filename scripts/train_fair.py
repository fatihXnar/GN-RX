"""Fair 2x2 comparison: the same backbone with a pointwise head or an RX head, one material at a time.

                       pointwise / conv head        RX head
  U-Net encoder only   PW   encoder + pointwise     RXE  encoder + RX
  full Compact U-Net   UN   Compact U-Net           URX  Compact U-Net + RX head

Encoder: the Compact U-Net down path exactly (double 3x3 conv, widths 16, 32, 64, 2x max pooling) plus its
128-channel 8x8 bottleneck, so four levels (64, 32, 16, 8 px).
  PW, RXE: each level -> 1x1 to d = 8 -> bilinear upsampling to 64x64 -> pointwise head d -> 32 -> 1 (PW)
           or RFF map + RX layer, score a_k log(1 + u_k) - t_k (RXE). Fused by a 1x1 conv over the levels.
  RXR:     as RXE, scored out of sample against a reference background: mean and covariance of the background
           pixels of the batch while training (1 - y on labeled crops, 1 - P on unlabeled), running averages at test.
  RXU:     RXR with the untrained encoder (0% only): 300 batches update the reference statistics (all pixels).
  UN:      the Compact U-Net (encoder, bottleneck, decoder with skips, 1x1 output conv).
  URX:     the same U-Net, with the 1x1 output conv replaced by 1x1 to d = 8 -> RFF map + RX layer,
           logit = a log(1 + u) - t. The RFF map is fixed and the RX layer has no weights.

Everything else is the same for all four models:
  steps 3000, batch 8, Adam 1e-3, gradient clipping 1, seed, and the labeled crops (the seeded subset used in
  train_gnrx_base.py). With labels (fraction > 0) the models train on the labeled crops only.
  Loss: 0.5 (BCE + Dice)(P, y) + 0.01 TV(P) + relu(mean P - 0.10), plus 0.1 L_var for the RX models (the scale
  of the features entering the fixed RFF map). No deep supervision.
  Zero labels (RX models only): all crops, the supervised term replaced by self-training
  BCE(P, sg[sigmoid(4 (mean_k log(1 + u_k) - log 4))]).
Results go to the same <out>/<Material>/results_s<seed>.json as train_gnrx_base.py. Example:
  python scripts/train_fair.py --sets ../Data/Synthetic/Cache/mixed_v1 --out runs/supervised --materials Asphalt
Unknown result names are skipped, so a run can be extended with more variants, fractions or seeds.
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

from gnrx.controls import CompactUNet, _double_conv
from gnrx.data.textures import MATERIALS, load_set
from gnrx.evaluate import auprc, auroc
from gnrx.layer import LRRX, Status, flatten_positions
from gnrx.losses import var_loss
from gnrx.results import write_result
from gnrx.weights import save_weights, weight_path
from gnrx.losses import pixel_loss, tv2d
from gnrx.evaluate import per_kind

NAMES = {"PW": "Fair: U-Net encoder + pointwise", "RXE": "Fair: U-Net encoder + RX",
         "UN": "Fair: Compact U-Net", "URX": "Fair: Compact U-Net + RX head",
         "RXR": "Fair: U-Net encoder + reference RX",
         "RXU": "Fair: Untrained encoder + reference RX",
         "PWRX": "Fair: U-Net encoder + pointwise + in-crop RX"}


class RXHead(torch.nn.Module):
    """1x1 to d, RFF map, RX layer on the 64x64 positions. Returns log(1 + u) (B, H, W), eta_v, failure flag."""

    def __init__(self, c_in: int, d: int = 8, D: int = 16):
        super().__init__()
        self.proj = torch.nn.Conv2d(c_in, d, 1)
        self.rx = LRRX(d, D)

    def project(self, f: torch.Tensor, size) -> torch.Tensor:
        z = self.proj(f)
        return z if z.shape[2:] == size else F.interpolate(z, size=size, mode="bilinear", align_corners=False)

    def forward(self, f: torch.Tensor, size):
        z = self.project(f, size)
        out = self.rx(flatten_positions(z))
        valid = (out.status == int(Status.VALID)).view(-1, 1)
        lu = torch.log1p(torch.where(valid, out.u, torch.ones_like(out.u))).view(z.shape[0], *size)
        return lu, out.eta_v, bool((out.status == int(Status.FAILURE)).any())


class EncoderModel(torch.nn.Module):
    """PW (rx=False) and RXE (rx=True): the U-Net down path and bottleneck, one head per level, 1x1 fusion."""

    def __init__(self, in_channels: int, rx: bool, width: int = 16, d: int = 8):
        super().__init__()
        self.rx = rx
        w = [width, 2 * width, 4 * width, 8 * width]
        self.blocks = torch.nn.ModuleList([_double_conv(in_channels, w[0]), _double_conv(w[0], w[1]),
                                           _double_conv(w[1], w[2]), _double_conv(w[2], w[3])])
        if rx:
            self.heads = torch.nn.ModuleList([RXHead(c, d) for c in w])
            self.a0 = torch.nn.Parameter(torch.zeros(4))
            self.t = torch.nn.Parameter(torch.full((4,), math.log1p(3.0)))
        else:
            self.proj = torch.nn.ModuleList([torch.nn.Conv2d(c, d, 1) for c in w])
            self.heads = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(d, 32, 1), torch.nn.GELU(),
                                                                  torch.nn.Conv2d(32, 1, 1)) for _ in w])
        self.fuse = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            self.fuse.weight.fill_(0.25); self.fuse.bias.zero_()

    def levels(self, x):
        feats, h = [], x
        for k, block in enumerate(self.blocks):
            h = block(h if k == 0 else F.max_pool2d(h, 2))
            feats.append(h)
        return feats

    def rx_inputs(self, x):
        """Projected and upsampled features per level (for the RFF bandwidth)."""
        size = x.shape[2:]
        return [hd.project(f, size) for hd, f in zip(self.heads, self.levels(x))]

    def forward(self, x):
        size = x.shape[2:]
        feats = self.levels(x)
        if not self.rx:
            ls = [hd(F.interpolate(p(f), size=size, mode="bilinear", align_corners=False))[:, 0]
                  for p, hd, f in zip(self.proj, self.heads, feats)]
            return self.fuse(torch.stack(ls, 1))[:, 0], None, None, False
        lus, etas, fail = [], [], False
        for hd, f in zip(self.heads, feats):
            lu, eta, fl = hd(f, size)
            lus.append(lu); etas.append(eta); fail = fail or fl
        lu = torch.stack(lus, 1)
        ls = torch.exp(self.a0)[None, :, None, None] * lu - self.t[None, :, None, None]
        return self.fuse(ls)[:, 0], lu, torch.stack(etas, 1), fail


class RefRXEncoder(torch.nn.Module):
    """RXR: the RXE encoder and fusion, scored against a reference background instead of the crop itself.

    Per level k: phi = RFF(upsampled 1x1 projection). Background mean mu_k and covariance C_k come from the
    background pixels of the whole batch while training (weights w = 1 - y on labeled crops, w = 1 - sg(P) on
    unlabeled crops), and from running averages of those batch statistics at test time. Score
    u = (phi - mu)^T (C + ridge)^-1 (phi - mu) / D, out of sample. No fixed total and no masking by the crop's
    own anomaly, and the same background model for every test crop.
    """

    def __init__(self, in_channels: int, width: int = 16, d: int = 8, D: int = 16, momentum: float = 0.02,
                 ridge: float = 1e-3):
        super().__init__()
        self.enc = EncoderModel(in_channels, True, width, d)
        self.heads, self.a0, self.t, self.fuse = self.enc.heads, self.enc.a0, self.enc.t, self.enc.fuse
        self.momentum, self.ridge, self.D = momentum, ridge, D
        self.register_buffer("mu", torch.zeros(4, D))
        self.register_buffer("C", torch.eye(D).repeat(4, 1, 1))
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool))

    def rx_inputs(self, x):
        return self.enc.rx_inputs(x)

    def phis(self, x):
        size = x.shape[2:]
        return [hd.rx.rff(flatten_positions(hd.project(f, size))) for hd, f in zip(self.heads, self.enc.levels(x))]

    def score(self, phis, w=None):
        """w (B, N) background weights in training mode; None uses the running statistics."""
        lus, etas = [], []
        for k, Phi in enumerate(phis):
            Z0 = Phi - Phi.mean(1, keepdim=True)
            etas.append(Z0.pow(2).sum((1, 2)) / Phi.pow(2).sum((1, 2)))
            if w is not None:
                f, ww = Phi.flatten(0, 1), w.flatten()
                ww = ww / ww.sum()
                mu = ww @ f
                Zc = f - mu
                C = (Zc * ww[:, None]).T @ Zc
                with torch.no_grad():
                    if not bool(self.ready):
                        self.mu[k], self.C[k] = mu, C
                    else:
                        self.mu[k].lerp_(mu, self.momentum); self.C[k].lerp_(C, self.momentum)
            else:
                mu, C = self.mu[k], self.C[k]
            C = C + self.ridge * C.diagonal().mean() * torch.eye(self.D, device=C.device)
            Z = Phi - mu
            Cinv = torch.cholesky_inverse(torch.linalg.cholesky(C))     # D x D, then one matrix product
            u = ((Z @ Cinv) * Z).sum(-1) / self.D
            lus.append(torch.log1p(u.clamp(min=0)))
        return lus, etas

    def forward(self, x, w=None):
        B, _, H, W = x.shape
        lus, etas = self.score(self.phis(x), None if (w is None or not self.training) else w)
        if self.training and w is not None:
            self.ready.fill_(True)
        lu = torch.stack(lus, 1).view(B, 4, H, W)
        ls = torch.exp(self.a0)[None, :, None, None] * lu - self.t[None, :, None, None]
        return self.fuse(ls)[:, 0], lu, torch.stack(etas, 1), False


class UNetRX(CompactUNet):
    """URX: the Compact U-Net with its 1x1 output conv replaced by an RX head (logit = a log(1 + u) - t)."""

    def __init__(self, in_channels: int, width: int = 16, d: int = 8):
        super().__init__(in_channels, width)
        del self.out
        self.head = RXHead(width, d)
        self.a0 = torch.nn.Parameter(torch.zeros(1))
        self.t = torch.nn.Parameter(torch.full((1,), math.log1p(3.0)))

    def decoder_features(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            x = merge(torch.cat([up(x), skip], dim=1))
        return x

    def rx_inputs(self, x):
        return [self.head.project(self.decoder_features(x), x.shape[2:])]

    def forward(self, x):
        lu, eta, fail = self.head(self.decoder_features(x), x.shape[2:])
        return torch.exp(self.a0) * lu - self.t, lu[:, None], eta[:, None], fail


class PWInCropRX(torch.nn.Module):
    """PWRX (Nov. 2026, the reviewer's baseline "add RX to a segmentation network"): PW plus the in-crop RX term of
    CN-RX, logit = exp(a0) log(1 + u_x) - t + PW(x), with u_x classical RX against the statistics of each crop
    (train_gnrx_base.in_crop_rx) and the fusion layer of PW at zero, so the untrained model is classical RX, as CN-RX.
    The difference to CN-RX is the network: the PW encoder and heads instead of the CN-RX encoder, reference
    statistics and Schur feature term."""

    def __init__(self, in_channels: int, width: int = 16):
        super().__init__()
        self.pw = EncoderModel(in_channels, False, width)
        with torch.no_grad():
            self.pw.fuse.weight.zero_(); self.pw.fuse.bias.zero_()
        self.a0 = torch.nn.Parameter(torch.zeros(()))
        self.t = torch.nn.Parameter(torch.tensor(math.log1p(3.0)))

    def forward(self, x):
        from train_gnrx_base import in_crop_rx
        B, _, H, W = x.shape
        u_x = in_crop_rx(x).view(B, H, W)
        return torch.exp(self.a0) * torch.log1p(u_x) - self.t + self.pw(x)[0], None, None, False


class PlainUNet(CompactUNet):
    def forward(self, x):
        return super().forward(x), None, None, False


def build(kind: str, c: int, width: int = 16):
    """width: channels of the first level (doubled per level); 16 is the size used in the paper (PW 298k, U-Net 483k).
    Matched to the CN-RX family (tiny / S / L: 18,908 / 73,476 / 881,996): PW 4 / 8 / 28
    (20,557 / 76,369 / 904,069), U-Net 22 (912,627) at the L size."""
    return {"PW": lambda: EncoderModel(c, False, width), "RXE": lambda: EncoderModel(c, True, width),
            "UN": lambda: PlainUNet(c, width), "PWRX": lambda: PWInCropRX(c, width), "URX": lambda: UNetRX(c, width), "RXR": lambda: RefRXEncoder(c, width),
            "RXU": lambda: RefRXEncoder(c, width)}[kind]()


def rx_heads(m):
    return list(m.heads) if isinstance(m, (EncoderModel, RefRXEncoder)) else [m.head]


def train(kind: str, X, Y, fraction: float, steps: int, seed: int, device: str, batch: int = 8,
          lam_tv=0.01, lam_area=1.0, rho=0.10, u_ref=3.0, u_slope=4.0):
    torch.manual_seed(seed)
    if fraction > 0:                                         # the labeled crops only, the subset of train_gnrx_base
        keep = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed + 23))[:round(fraction * len(X))]
        X, Y = X[keep], Y[keep]
    m = build(kind, X.shape[1]).to(device)
    rx = kind in ("RXE", "URX", "RXR", "RXU")
    if kind == "RXU":                                        # untrained encoder: only the reference statistics
        steps = min(steps, 300)
    gen = torch.Generator().manual_seed(seed)
    eta0 = None
    if rx:                                                   # sigma and eta0 per RX head from the untrained network
        with torch.no_grad():
            per = None
            for i in range(0, len(X), 50):
                zs = [flatten_positions(z).cpu() for z in m.rx_inputs(X[i:i + 50].to(device))]
                per = [[z] for z in zs] if per is None else [p + [z] for p, z in zip(per, zs)]
            eta0 = []
            for k, (hd, zs) in enumerate(zip(rx_heads(m), per)):
                f = torch.cat(zs)
                pick = torch.randint(0, f.shape[1], (f.shape[0], 256), generator=gen)
                hd.rx.rff.initialize(torch.gather(f, 1, pick[..., None].expand(-1, -1, f.shape[2])).flatten(0, 1),
                                     seed=seed + k)
                eta = torch.cat([hd.rx(f[i:i + 50].to(device)).eta_v.cpu() for i in range(0, len(f), 50)])
                eta0.append(float(eta.median()))
            eta0 = torch.tensor(eta0, device=device)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3)
    skipped = 0
    m.train()
    for _ in range(steps):
        idx = torch.randint(len(X), (batch,), generator=gen)
        x, y = X[idx].to(device), Y[idx].to(device).float()
        if kind == "RXU":
            with torch.no_grad():
                m(x, torch.ones(x.shape[0], x.shape[2] * x.shape[3], device=device))
            continue
        if kind == "RXR":                                    # background weights for the reference statistics
            if fraction > 0:
                w = (1.0 - y).flatten(1)
            else:
                with torch.no_grad():
                    m.eval(); p0 = torch.sigmoid(m(x)[0]) if bool(m.ready) else torch.zeros_like(y); m.train()
                w = (0.02 + 0.98 * (1.0 - p0)).flatten(1)
            logit, lu, eta, fail = m(x, w)
        else:
            logit, lu, eta, fail = m(x)
        if fail:
            skipped += 1
            continue
        log_P = F.logsigmoid(logit)
        P = log_P.exp()
        if fraction > 0:
            loss = pixel_loss(log_P, y)
        else:
            tgt = torch.sigmoid(u_slope * (lu.mean(1) - math.log1p(u_ref))).detach()
            loss = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none").flatten(1).mean(1)
        loss = (loss + lam_tv * tv2d(P) + lam_area * F.relu(P.flatten(1).mean(1) - rho)).mean()
        if rx:
            loss = loss + 0.1 * var_loss(eta, eta0[None], 1e-6).mean()
        if not torch.isfinite(loss):
            skipped += 1
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if rx:
            with torch.no_grad():
                m.a0.clamp_(min=0.0)
    return m.eval(), sum(p.numel() for p in params), skipped


@torch.no_grad()
def predict(m, X, device):
    bs = max(1, int(50 * (64 / X.shape[-1]) ** 2))                     # batch by resolution
    # logits: the same ranking as sigmoid(logit), without float32 ties at 1.0 (sigmoid(x) == 1 for x > ~17)
    return torch.cat([m(X[i:i + bs].to(device))[0].float().cpu() for i in range(0, len(X), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--variants", nargs="+", default=["UN", "URX", "PW", "RXE"], choices=list(NAMES))
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.25, 0.1, 0.0])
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
            for v in a.variants:
                if frac <= 0 and v in ("PW", "UN"):        # no signal without labels
                    continue
                if frac > 0 and v == "RXU":                 # the untrained control is a zero-label model
                    continue
                name = f"{NAMES[v]} {frac:.0%}"
                res = json.loads(path.read_text()) if path.exists() else {}
                if name in res:
                    continue
                t0 = time.time()
                m, n, skipped = train(v, X, Y, frac, a.steps, a.seed, a.device)
                s = predict(m, Xt, a.device)
                r = {"AUPRC": auprc(s, Yt), "AUROC": auroc(s, Yt), "per kind": per_kind(s, Yt, Kt), "parameters": n,
                     "steps": a.steps, "skipped updates": skipped, "train seconds": time.time() - t0, "score": "logit"}
                if hasattr(m, "a0"):
                    r["a"] = torch.exp(m.a0).tolist()
                if v in ("PW", "UN"):
                    wp = save_weights(weight_path(a.out, mat, name, a.seed), v, {"in_channels": X.shape[1]},
                                      {"model": m})
                    r["weights"] = str(wp.relative_to(a.out))
                write_result(path, name, r, float(Yt.float().mean()))   # locked, atomic (several jobs write here)
                print(f"{mat} {name}: AUPRC {r['AUPRC']:.3f} ({r['train seconds']:.0f} s, {n} parameters)", flush=True)


if __name__ == "__main__":
    main()
