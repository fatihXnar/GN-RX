"""CN-RX + masked-autoencoder training (and optionally the Gaussianization loss). Zero-label test script.

Question: can a label-free signal make the encoder features sensitive to anomalies, so that the feature term
lifts the 0% score above classical RX? (Gaussianization alone made the features calibrated but not informative.)

Masked reconstruction (training only):
  * the crop is masked: random 8x8 patches (40% of the area) are set to 0 (the standardized mean);
  * the encoder runs on the masked crop and gives f_m (the same 24 feature channels as CN-RX);
  * decoder: a per-pixel MLP on f_m (1x1 convs 24 -> 32 -> c, no spatial operations, about 900 parameters),
    so all spatial context must already be in the features;
  * L_R = mean squared error on the masked pixels only.
  The decoder is dropped after training. The inference model is CN-RX unchanged.
Per step: one forward pass on the masked crop (L_R) and the usual pass on the full crop (reference statistics and,
if lam_g > 0, the Gaussianization loss L_G of train_gnrx_g.py). Loss = lam_r L_R + lam_g L_G.

0% scores: "logit" (b = 0, exactly RX), "sum" c u(x) + df u(f | x), "equal" log(1 + u(x)) + log(1 + u(f | x)),
"dimw" (c log(1 + u(x)) + df log(1 + u(f | x))) / (c + df), each term weighted by its number of dimensions
(recorded only, the main 0% score stays "equal").
Also: first-layer low-pass share, the mean over first-layer 3x3 kernels of (sum w)^2 / (9 sum w^2).
It is 1 for a box filter and about 1/9 for random kernels.

With labels (--fractions 0.1 0.25): the CN-RX batches and supervised loss, plus lam_r L_R on all crops, score = logit.
Pretraining (--pretrain-steps N, with labels only): first N label-free masked-reconstruction steps on all
training crops (the 0% model), then the decoder is dropped and the encoder and reference statistics are fine-tuned
with the CN-RX loss (lam_r and lam_g as given, usually 0). Tag " pre<N>".
Masking: --patch and --ratio (default 8 and 0.4, a tag " p<patch> r<ratio>" is added otherwise).
Results: <out>/<Material>/results_s<seed>.json, names "CN-RX+MAE <lam_r> G <lam_g>[ p.. r..] (3 levels) <frac>".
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

from gnrx.data.textures import load_set
from gnrx.evaluate import auprc
from gnrx.results import write_result
from gnrx.weights import save_weights, weight_path
from train_gnrx_g import GNRXBaseG, gauss_loss, predict, diagnostics
from gnrx.losses import pixel_loss, tv2d
from gnrx.evaluate import per_kind


def patch_mask(B, H, W, patch=8, ratio=0.4, device="cpu"):
    """(B, 1, H, W) mask, 1 = hidden."""
    gh, gw = H // patch, W // patch
    m = (torch.rand(B, 1, gh, gw, device=device) < ratio).float()
    return F.interpolate(m, size=(H, W), mode="nearest")


def lowpass_share(m) -> float:
    w = m.blocks[0][0].weight.detach() if isinstance(m.blocks[0], torch.nn.Sequential) else None
    if w is None:
        w = next(p for p in m.blocks[0].parameters() if p.dim() == 4).detach()
    s = w.sum((-1, -2)) ** 2 / (w.shape[-1] * w.shape[-2] * (w ** 2).sum((-1, -2)).clamp(min=1e-12))
    return float(s.mean())


@torch.no_grad()
def predict_dimw(m, X, device):
    """Dimension-weighted 0% score: (c log(1 + u(x)) + df log(1 + u(f | x))) / (c + df)."""
    out = []
    for i in range(0, len(X), 50):
        _, u_x, u_fx = m(X[i:i + 50].to(device))
        out.append(((m.c * torch.log1p(u_x) + m.df * torch.log1p(u_fx)) / (m.c + m.df)).float().cpu())
    return torch.cat(out)


def train(X, steps, seed, device, lam_r, lam_g, levels=3, batch=8, patch=8, ratio=0.4, Y=None, fraction=0.0,
          lam_tv=0.01, lam_area=1.0, rho=0.10, init=None):
    """fraction = 0: label-free (L_R, L_G only). fraction > 0: the CN-RX batches (4 labeled + 4 unlabeled, or 8
    labeled at 100%) and the CN-RX supervised loss on the labeled crops, plus lam_r L_R (all crops of the batch)
    and lam_g L_G. The labeled subset is the same seeded subset as train_gnrx_base.py."""
    torch.manual_seed(seed)
    n = len(X)
    labeled = torch.zeros(n, dtype=torch.bool)
    if fraction > 0:
        labeled[torch.randperm(n, generator=torch.Generator().manual_seed(seed + 23))[:round(fraction * n)]] = True
    L_idx, U_idx = labeled.nonzero()[:, 0], (~labeled).nonzero()[:, 0]
    m = GNRXBaseG(X.shape[1], levels).to(device)
    if init is not None:                                # pretrained encoder and reference statistics, fresh scalars
        m.load_state_dict(init.state_dict())
        with torch.no_grad():
            m.a0.zero_(); m.b.zero_(); m.t.fill_(math.log1p(3.0))
    dec = torch.nn.Sequential(torch.nn.Conv2d(m.df, 32, 1), torch.nn.ReLU(), torch.nn.Conv2d(32, X.shape[1], 1)).to(device)
    scal = [m.a0, m.b, m.t]
    enc = [p for n_, p in m.named_parameters() if n_ not in ("a0", "b", "t")]
    opt = torch.optim.Adam([{"params": enc + list(dec.parameters()), "lr": 1e-3}, {"params": scal, "lr": 1e-2}])
    gen = torch.Generator().manual_seed(seed)
    nl = batch if len(U_idx) == 0 else (0 if len(L_idx) == 0 else batch // 2)
    lp0 = lowpass_share(m)
    m.train()
    hist = []
    for step in range(steps):
        parts = []
        if nl:
            parts.append(L_idx[torch.randint(len(L_idx), (nl,), generator=gen)])
        if batch - nl:
            parts.append(U_idx[torch.randint(len(U_idx), (batch - nl,), generator=gen)])
        idx = torch.cat(parts)
        x = X[idx].to(device)
        y = Y[idx].to(device).float() if Y is not None else torch.zeros(batch, *x.shape[2:], device=device)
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
        lg = torch.zeros(())
        if lam_g > 0:
            lg = gauss_loss(m._phi_grad, w, m.c)
            loss = loss + lam_g * lg
        lr_ = torch.zeros(())
        if lam_r > 0:
            mk = patch_mask(batch, x.shape[2], x.shape[3], patch, ratio, device)
            xr = dec(m.features(x * (1.0 - mk)))
            lr_ = (((xr - x) ** 2) * mk).sum() / (mk.sum() * x.shape[1]).clamp(min=1.0)
            loss = loss + lam_r * lr_
        if step % 100 == 0:
            hist.append([round(float(lr_.detach()), 4), round(float(lg.detach()), 4)])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(enc + list(dec.parameters()) + scal, 1.0); opt.step()
        with torch.no_grad():
            m.a0.clamp_(min=-3.0); m.b.clamp_(min=0.0)
    return m.eval(), hist, lp0, lowpass_share(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["Wood", "Asphalt", "Farmland"])
    ap.add_argument("--configs", nargs="+", default=["1:0", "1:0.3"], help="lam_r:lam_g pairs")
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.0])
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--ratio", type=float, default=0.4)
    ap.add_argument("--pretrain-steps", type=int, default=0,
                    help="label-free masked-reconstruction pretraining (lam_r 1, all training crops, no labels) before "
                         "the labeled training; the decoder is dropped after pretraining")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from gnrx.gpu import limit_gpu_memory
    limit_gpu_memory(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    sets = Path(a.sets)
    mask_tag = "" if (a.patch, a.ratio) == (8, 0.4) else f" p{a.patch} r{a.ratio:g}"
    if a.pretrain_steps:
        mask_tag += f" pre{a.pretrain_steps}"
    for seed in a.seeds:
        for mat in a.materials:
            X, Y, _ = load_set(sets / mat, "Train")
            Xv, Yv, _ = load_set(sets / mat, "Validation")
            Xt, Yt, Kt = load_set(sets / mat, "Test")
            out = Path(a.out) / mat
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"results_s{seed}.json"
            for frac in a.fractions:
                for cfg in a.configs:
                    lam_r, lam_g = (float(v) for v in cfg.split(":"))
                    name = f"CN-RX+MAE {lam_r:g} G {lam_g:g}{mask_tag} (3 levels) {frac:.0%}"
                    res = json.loads(path.read_text()) if path.exists() else {}
                    if name in res:
                        continue
                    t0 = time.time()
                    try:
                        init = None
                        if a.pretrain_steps and frac > 0:
                            init, _, _, _ = train(X, a.pretrain_steps, seed, a.device, 1.0, 0.0, patch=a.patch,
                                                  ratio=a.ratio)
                        m, hist, lp0, lp1 = train(X, a.steps, seed, a.device, lam_r, lam_g, patch=a.patch, ratio=a.ratio,
                                                  Y=Y, fraction=frac, init=init)
                        t_train = time.time() - t0
                        s, s_sum, s_eq, t_inf = predict(m, Xt, a.device)
                        sv, sv_sum, sv_eq, _ = predict(m, Xv, a.device)
                        s_dw, sv_dw = predict_dimw(m, Xt, a.device), predict_dimw(m, Xv, a.device)
                        diag = diagnostics(m, Xt, Yt, a.device)
                    except Exception as e:
                        if isinstance(e, torch.cuda.OutOfMemoryError):
                            raise
                        print(f"{mat} s{seed} {name}: FAILED ({type(e).__name__}: {e})", flush=True)
                        continue
                    r = {"AUPRC logit": auprc(s, Yt), "AUPRC sum": auprc(s_sum, Yt), "AUPRC equal": auprc(s_eq, Yt),
                         "validation AUPRC logit": auprc(sv, Yv), "validation AUPRC sum": auprc(sv_sum, Yv),
                         "validation AUPRC equal": auprc(sv_eq, Yv),
                         "AUPRC dimw": auprc(s_dw, Yt), "validation AUPRC dimw": auprc(sv_dw, Yv),
                         "per kind dimw": per_kind(s_dw, Yt, Kt),
                         "per kind logit": per_kind(s, Yt, Kt), "per kind equal": per_kind(s_eq, Yt, Kt),
                         "lam_r": lam_r, "lam_g": lam_g, "patch": a.patch, "ratio": a.ratio, "fraction": frac,
                         "steps": a.steps, "train seconds": t_train, "inference ms per crop": 1000 * t_inf,
                         "device": a.device, "a": float(torch.exp(m.a0.detach())), "b": float(m.b.detach()),
                         "low-pass share first layer (init, trained)": [lp0, lp1], "history [L_R, L_G]": hist, **diag}
                    # main score: logit with labels; at 0% the logit is exactly RX, the feature score is "equal"
                    r["AUPRC"] = r["AUPRC equal"] if frac == 0 else r["AUPRC logit"]
                    r["validation AUPRC"] = r["validation AUPRC equal"] if frac == 0 else r["validation AUPRC logit"]
                    r["AUPRC logit (= RX)" if frac == 0 else "AUPRC logit"] = r.pop("AUPRC logit")
                    wp = save_weights(weight_path(a.out, mat, name, seed), "GNRXBase",
                                      {"in_channels": m.c, "levels": len(m.blocks)}, {"model": m})
                    r["weights"] = str(wp.relative_to(a.out))
                    write_result(path, name, r, float(Yt.float().mean()))   # locked, atomic (several jobs write here)
                    print(f"{mat} s{seed} {name}: AUPRC {r['AUPRC']:.3f} (val {r['validation AUPRC']:.3f}) "
                          f"equal {r['AUPRC equal']:.3f} b={r['b']:.2f} lowpass {lp0:.2f}->{lp1:.2f} "
                          f"L_R {hist[-1][0]:.3f} varz {diag['calib var z']:.2f} FAR {diag['FAR at chi2 0.99']:.3f} "
                          f"({t_train:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
