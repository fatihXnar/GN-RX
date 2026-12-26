"""CN-RX + Gaussianization (calibration) loss. Test script, the main model stays in train_gnrx_base.py.

Idea: train the encoder so that the conditional feature term of the background follows the chi-square law that
RX assumes. If the background features are Gaussian, q = 24 u(f | x) ~ chi2(24). The Wilson-Hilferty transform
z = ((q / k)^(1/3) - (1 - 2 / (9k))) / sqrt(2 / (9k)) is then close to N(0, 1).

Loss L_G (no labels needed, all crops of the batch):
  * batch statistics with gradient: weighted mean and covariance of [x, f] (relative ridge 1e-3), weights
    1 - y (labeled) and 1 - P (unlabeled, P without gradient);
  * K = 4096 background pixels drawn with probability proportional to the weights;
  * q = u([x, f]) - u(x) for these pixels (the exact conditional term), z by Wilson-Hilferty;
  * sorted z against the N(0, 1) quantiles (1D Wasserstein-2), the top 2% trimmed (anomalies hiding in the
    unlabeled background). Two-sided shape matching: shrinking the spread is penalized like inflating it,
    so the "sphere" solution (all background at one radius) is not rewarded.
Only the encoder gets gradient from L_G (x has no parameters). The pixel term u(x) is untouched.

Total loss: supervised loss on labeled crops (as in train_gnrx_base.py) + lam_g L_G.
At 0%: the encoder is trained with L_G alone (3000 steps). The logit keeps b = 0 (exactly RX). The tuning-free
"sum" score c u(x) + df u(f | x) (the joint Mahalanobis distance, both parts chi-square scaled) is the main
0% score. The "equal" score log(1 + u(x)) + log(1 + u(f | x)) (both terms with mean about 1) is reported too.

Diagnostics written to the results (test background pixels, against the reference statistics):
  calib var z, calib W2 (central 98%), FAR at the chi2(24) 0.99 quantile (target 0.010), effective rank and
  condition number of the conditional covariance C_ff - C_fx C_xx^-1 C_xf.
Validation AUPRC is stored as well, so lam_g can be chosen on validation.

Results: <out>/<Material>/results_s<seed>.json, names "CN-RX+G <lam> (3 levels) <frac>".
Example:
  python scripts/train_gnrx_g.py --sets ../Data/Synthetic/Cache/mixed_v1 --out runs/gauss --materials Wood --lams 0 0.3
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

from gnrx.data.textures import MATERIALS, load_set
from gnrx.evaluate import auprc, auroc
from train_gnrx_base import GNRXBase
from gnrx.fastmath import chol_inverse
from gnrx.losses import pixel_loss, tv2d
from gnrx.evaluate import per_kind


def wilson_hilferty(q: torch.Tensor, k: int) -> torch.Tensor:
    s = 2.0 / (9.0 * k)
    return ((q.clamp(min=1e-4) / k) ** (1.0 / 3.0) - (1.0 - s)) / math.sqrt(s)


def chi2_quantile(p: float, k: int) -> float:
    s = 2.0 / (9.0 * k)
    z = math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * p - 1.0)).item()
    return k * (1.0 - s + z * math.sqrt(s)) ** 3


def conditional_q(Z: torch.Tensor, C: torch.Tensor, c: int) -> torch.Tensor:
    """Z (n, Dt) centred, C (Dt, Dt) -> q = u([x, f]) - u(x) (unnormalized, about chi2(Dt - c) on background)."""
    Zx = Z[:, :c]
    return ((Z @ chol_inverse(C)) * Z).sum(-1) - ((Zx @ chol_inverse(C[:c, :c])) * Zx).sum(-1)


def gauss_loss(Phi: torch.Tensor, w: torch.Tensor, c: int, ridge: float = 1e-3, k: int = 4096, trim: float = 0.02):
    """Phi (B, N, Dt) with gradient, w (B, N) background weights without gradient."""
    f, ww = Phi.flatten(0, 1), w.flatten()
    ww = ww / ww.sum()
    mu = ww @ f
    Z = f - mu
    C = (Z * ww[:, None]).T @ Z
    C = C + ridge * C.diagonal().mean() * torch.eye(C.shape[0], device=C.device)
    idx = torch.multinomial(ww.detach(), k, replacement=True)
    df = Phi.shape[2] - c
    z = torch.sort(wilson_hilferty(conditional_q(Z[idx], C, c), df)).values
    p = (torch.arange(k, device=Phi.device, dtype=Phi.dtype) + 0.5) / k
    target = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
    keep = p < 1.0 - trim
    return ((z[keep] - target[keep]) ** 2).mean()


class GNRXBaseG(GNRXBase):
    """CN-RX that keeps the features of the last forward pass with gradient (for L_G, no second pass)."""
    def phi(self, x):
        P = super().phi(x)
        self._phi_grad = P
        return P


def train(X, Y, fraction, steps, seed, device, lam_g, levels=3, batch=8, lam_tv=0.01, lam_area=1.0, rho=0.10):
    torch.manual_seed(seed)
    n = len(X)
    labeled = torch.zeros(n, dtype=torch.bool)
    labeled[torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))[:round(fraction * n)]] = True
    L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
    m = GNRXBaseG(X.shape[1], levels).to(device)
    params = [p for p in m.parameters() if p.requires_grad]
    scal = [m.a0, m.b, m.t]
    opt = torch.optim.Adam([{"params": [p for p in params if all(p is not q for q in scal)], "lr": 1e-3},
                            {"params": scal, "lr": 1e-2}])
    gen = torch.Generator().manual_seed(seed)
    nl = batch if len(U_idx) == 0 else (0 if len(L_idx) == 0 else batch // 2)
    if nl == 0 and lam_g == 0:
        steps = min(steps, 300)                         # nothing to fit: only the reference statistics
    m.train()
    hist = []
    for step in range(steps):
        parts = []
        if nl:
            parts.append(L_idx[torch.randint(len(L_idx), (nl,), generator=gen)])
        if batch - nl:
            parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
        idx = torch.cat(parts)
        x, y = X[idx].to(device), Y[idx].to(device).float()
        is_lab = torch.zeros(batch, dtype=torch.bool, device=device)
        is_lab[:nl] = True
        if not bool(m.ready):
            with torch.no_grad():
                m.update_reference(m.phi(x), torch.where(is_lab[:, None, None], 1.0 - y, torch.ones_like(y))
                                   .flatten(1).clamp(min=0.02))
        logit, _, _ = m(x)
        with torch.no_grad():
            w = torch.where(is_lab[:, None, None], 1.0 - y, 1.0 - torch.sigmoid(logit)).flatten(1).clamp(min=0.02)
            m.update_reference(m.last_phi, w)
        loss = torch.zeros((), device=device)
        if nl:
            log_P = F.logsigmoid(logit[:nl])
            P = log_P.exp()
            loss = loss + (pixel_loss(log_P, y[:nl]) + lam_tv * tv2d(P)
                           + lam_area * F.relu(P.flatten(1).mean(1) - rho)).mean()
        if lam_g > 0:
            lg = gauss_loss(m._phi_grad, w, m.c)
            loss = loss + lam_g * lg
            if step % 100 == 0:
                hist.append(round(float(lg.detach()), 4))
        if not loss.requires_grad:
            continue
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        with torch.no_grad():
            m.a0.clamp_(min=-3.0); m.b.clamp_(min=0.0)
    return m.eval(), sum(p.numel() for p in params), hist


@torch.no_grad()
def predict(m, X, device):
    t0 = time.time()
    lo, su, eq = [], [], []
    for i in range(0, len(X), 50):
        logit, u_x, u_fx = m(X[i:i + 50].to(device))
        lo.append(logit.float().cpu())
        su.append((m.c * u_x + m.df * u_fx).float().cpu())
        eq.append((torch.log1p(u_x) + torch.log1p(u_fx)).float().cpu())
    return torch.cat(lo), torch.cat(su), torch.cat(eq), (time.time() - t0) / len(X)


@torch.no_grad()
def diagnostics(m, X, Y, device, trim=0.02):
    """Calibration of the conditional term on background pixels of X, against the reference statistics."""
    qs = []
    for i in range(0, len(X), 50):
        _, _, u_fx = m(X[i:i + 50].to(device))
        qs.append((m.df * u_fx).float().cpu()[Y[i:i + 50] == 0])
    q = torch.cat(qs)
    z = torch.sort(wilson_hilferty(q, m.df)).values
    n = len(z)
    p = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    target = (math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)).float()
    keep = (p > trim / 2) & (p < 1.0 - trim / 2)
    C = m.C.double().cpu() + m.ridge * m.C.diagonal().mean().double().cpu() * torch.eye(m.C.shape[0], dtype=torch.float64)
    c = m.c
    Cc = C[c:, c:] - C[c:, :c] @ torch.linalg.solve(C[:c, :c], C[:c, c:])
    ev = torch.linalg.eigvalsh(Cc).clamp(min=1e-300)
    pe = ev / ev.sum()
    return {"calib var z": float(z.var()), "calib W2": float(((z - target)[keep] ** 2).mean()),
            "FAR at chi2 0.99": float((q > chi2_quantile(0.99, m.df)).float().mean()),
            "effective rank": float(torch.exp(-(pe * pe.log()).sum())), "condition number": float(ev.max() / ev.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.0, 0.1, 0.25])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    sets = Path(a.sets)
    mats = [m for m in MATERIALS if (sets / m / "train.pt").exists()] if a.materials == ["all"] else a.materials
    for seed in a.seeds:
        for mat in mats:
            X, Y, _ = load_set(sets / mat, "Train")
            Xv, Yv, _ = load_set(sets / mat, "Validation")
            Xt, Yt, Kt = load_set(sets / mat, "Test")
            out = Path(a.out) / mat
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"results_s{seed}.json"
            for frac in a.fractions:
                for lam in a.lams:
                    if frac == 0 and lam == 0:
                        continue                        # that is classical RX, already known
                    name = f"CN-RX+G {lam:g} ({a.levels} levels) {frac:.0%}"
                    res = json.loads(path.read_text()) if path.exists() else {}
                    if name in res:
                        continue
                    t0 = time.time()
                    try:
                        m, n, hist = train(X, Y, frac, a.steps, seed, a.device, lam, levels=a.levels)
                        t_train = time.time() - t0
                        s, s_sum, s_eq, t_inf = predict(m, Xt, a.device)
                        sv, sv_sum, sv_eq, _ = predict(m, Xv, a.device)
                        diag = diagnostics(m, Xt, Yt, a.device)
                    except Exception as e:
                        print(f"{mat} s{seed} {name}: FAILED ({type(e).__name__}: {e})", flush=True)
                        continue
                    main_s, main_v = (s_sum, sv_sum) if frac == 0 else (s, sv)
                    r = {"AUPRC": auprc(main_s, Yt), "AUROC": auroc(main_s, Yt), "per kind": per_kind(main_s, Yt, Kt),
                         "validation AUPRC": auprc(main_v, Yv),
                         "score": "sum c u(x) + df u(f|x)" if frac == 0 else "logit",
                         "AUPRC logit": auprc(s, Yt), "AUPRC sum": auprc(s_sum, Yt), "AUPRC equal": auprc(s_eq, Yt),
                         "validation AUPRC logit": auprc(sv, Yv), "validation AUPRC sum": auprc(sv_sum, Yv),
                         "validation AUPRC equal": auprc(sv_eq, Yv),
                         "parameters": n, "steps": a.steps, "lam_g": lam, "train seconds": t_train,
                         "inference ms per crop": 1000 * t_inf, "device": a.device,
                         "a": float(torch.exp(m.a0.detach())), "b": float(m.b.detach()), "L_G history": hist, **diag}
                    res = json.loads(path.read_text()) if path.exists() else {}
                    res["chance"] = float(Yt.float().mean())
                    res[name] = r
                    path.write_text(json.dumps(res, indent=1))
                    print(f"{mat} s{seed} {name}: AUPRC {r['AUPRC']:.3f} (val {r['validation AUPRC']:.3f}) "
                          f"b={r['b']:.2f} varz={diag['calib var z']:.2f} FAR={diag['FAR at chi2 0.99']:.3f} "
                          f"rank={diag['effective rank']:.1f} ({t_train:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
