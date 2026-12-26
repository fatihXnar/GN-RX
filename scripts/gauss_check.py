"""Is the background of the learned feature space Gaussian?. Inference only, on defect-free images the models never saw.

For each trained GN-RX model, z = [x; f] of every real position of a defect-free image is scored against the
image's own background, as in the model: u = d^2 / D of the final (robust, EM) pass, and for comparison classical RX
of the same z (plain). If the background of z is Gaussian, d^2 = u D follows chi-square(D) (D = c + 12, all
dimensions informative after training). Reported, pooled over the images of a target:
* achieved false-alarm share of u > chi2.isf(alpha, D) / D for alpha = 1e-3, 1e-4 (plain and robust), and for the
  robust u with the trim factor simulated on Gaussian data of the same D through the same three passes (the share a
  Gaussian background would give; corrected threshold = the simulated (1 - alpha) quantile);
* quantile ratios: the empirical 0.9 / 0.99 / 0.999 quantile of d^2 over the chi-square(D) quantile (plain RX; 1 for a
  Gaussian background, > 1 heavier tails);
* Mardia's kurtosis ratio mean(d^4) / (D (D + 2)) (plain RX; 1 for a Gaussian background).
The untrained model (f = 0) gives the same measures for the raw input (dof c, D = c + 12) as the reference: what
training changes. Nothing is chosen; information for the CFAR paragraph.

  python scripts/gauss_check.py --mvtec-cal ../Data/Suite/real/MVTec_256 \\
      --mvtec-weights "runs/wide_mvtec/gnrx/{t}/weights/*.pt" \\
      --ksdd2 ../Data/Suite/real/KSDD2 --ksdd2-weights "runs/b/seg{n}/KSDD2/weights/*.pt" \\
      --groups 0 --out runs/gauss_check --device cpu
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics as stt  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from scipy.stats import chi2  # noqa: E402

import train_gnrx as TG  # noqa: E402

CATS = ["carpet", "grid", "leather", "tile", "wood"]
ALPHAS = (1e-3, 1e-4)
QS = (0.9, 0.99, 0.999)


@torch.no_grad()
def distances(net, X: torch.Tensor, device, bs: int = 4):
    """[(u_robust, u_plain, D) per image] of the real positions: z = [rx input; f], the model's own passes."""
    out = []
    m = net.m
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device)
        x, valid = net.split_valid(xb)
        x = TG.flatten_lowpass(x)
        f = net.feats(x)
        xr = net.rx_input(x, valid)
        c = xr.shape[1]
        Zn = torch.cat([xr, f], 1).flatten(2).transpose(1, 2).double()
        a = torch.exp(m.a0).double()
        hw, hb = m.head.weight.view(-1).double(), m.head.bias.double()
        st: dict = {}
        fn = lambda u: a * torch.log1p(u) - m.t.double() + TG.bound((Zn[..., c:] - st["mu"][:, None, c:]) @ hw + hb)
        ir, ip = {}, {}
        ur = TG.rx_image(Zn, net.rx, fn, net.trim, net.em_steps, net.ridge, net.split, ir, st, valid,
                         em_all=net.em_all)
        up = TG.rx_image(Zn, "plain", None, net.trim, 0, net.ridge, net.split, ip, None, valid)
        for j in range(len(xb)):
            v = slice(None) if valid is None else valid[j]
            z = Zn[j][v]
            S = torch.cov(z.t(), correction=0)                  # the image's own full covariance, no ridge
            out.append((ur[j][v].cpu(), up[j][v].cpu(), Zn.shape[2],
                        eigen_weights(ir["C"][j], S).cpu(), eigen_weights(ip["C"][j], S).cpu()))
    return out


def eigen_weights(C: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Weights w of d^2 = sum w_i chi2_1 for a Gaussian background with covariance S scored with the covariance C
    (ridge and trimming included): the eigenvalues of C^-1 S (via the symmetric L^-1 S L^-T, C = L L^T)."""
    L = torch.linalg.cholesky(C.double())
    A = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, S.double(), upper=False).t(), upper=False)
    return torch.linalg.eigvalsh(0.5 * (A + A.t())).clamp(min=0.0)


def wchi2_isf(w: torch.Tensor, alpha: float) -> float:
    """Upper alpha quantile of sum w_i chi2_1 (central), the four-cumulant approximation of Liu, Tang and Zhang
    (2009): a (noncentral) chi-square matched in mean, variance, skewness and kurtosis."""
    from scipy.stats import ncx2
    w = w.double()
    c1, c2, c3, c4 = (float((w ** k).sum()) for k in (1, 2, 3, 4))
    s1, s2 = c3 / c2 ** 1.5, c4 / c2 ** 2
    if s1 ** 2 > s2:
        a = 1.0 / (s1 - math.sqrt(s1 ** 2 - s2))
        delta = s1 * a ** 3 - a ** 2
        l = a ** 2 - 2 * delta
    else:
        a, delta = 1.0 / s1, 0.0
        l = c2 ** 3 / c3 ** 2
    mq, sq = c1, math.sqrt(2 * c2)
    mx, sx = l + delta, math.sqrt(2) * a
    x = float(ncx2.isf(alpha, l, delta)) if delta > 1e-12 else float(chi2.isf(alpha, l))
    return mq + sq * (x - mx) / sx


def wchi2_sf(w: torch.Tensor, q):
    """P(sum w_i chi2_1 > q) for an array q, the same four-cumulant approximation as wchi2_isf."""
    import numpy as np
    from scipy.stats import ncx2
    w = w.double()
    c1, c2, c3, c4 = (float((w ** k).sum()) for k in (1, 2, 3, 4))
    s1, s2 = c3 / c2 ** 1.5, c4 / c2 ** 2
    if s1 ** 2 > s2:
        a = 1.0 / (s1 - math.sqrt(s1 ** 2 - s2))
        delta = s1 * a ** 3 - a ** 2
        l = a ** 2 - 2 * delta
    else:
        a, delta = 1.0 / s1, 0.0
        l = c2 ** 3 / c3 ** 2
    x = (np.asarray(q, dtype=float) - c1) / math.sqrt(2 * c2) * math.sqrt(2) * a + l + delta
    return ncx2.sf(x, l, delta) if delta > 1e-12 else chi2.sf(x, l)


def t_nu(lam: torch.Tensor, d2: torch.Tensor) -> float:
    """The degrees of freedom of a multivariate-t background from the kurtosis of the distances of one image: with
    d^2 = Q / w, Q = sum a_i chi2_1, a = lam (nu - 2) / nu, w ~ Gamma(nu/2, rate nu/2): E[d^2] = sum lam and
    E[d^4] = ((sum lam)^2 + 2 sum lam^2) (nu - 2) / (nu - 4), so kappa = E[d^4] / ((sum lam)^2 + 2 sum lam^2) gives
    nu = (4 kappa - 2) / (kappa - 1); kappa <= 1: Gaussian (inf)."""
    lam = lam.double()
    k = float((d2.double() ** 2).mean()) / (float(lam.sum()) ** 2 + 2 * float((lam ** 2).sum()))
    return math.inf if k <= 1.0 + 1e-6 else (4 * k - 2) / (k - 1)


def t_isf(lam: torch.Tensor, nu: float, alpha: float, K: int = 400) -> float:
    """Upper alpha quantile of d^2 under the multivariate-t background (scale mixture of the Gaussian law over K
    quantiles of the Gamma mixing variable), by bisection on log t."""
    import numpy as np
    from scipy.stats import gamma
    if not math.isfinite(nu) or nu > 1e4:
        return wchi2_isf(lam, alpha)
    a = lam.double() * (nu - 2) / nu
    w = gamma.ppf((np.arange(K) + 0.5) / K, nu / 2, scale=2 / nu)
    sf = lambda t: float(np.mean(wchi2_sf(a, t * w)))
    lo = wchi2_isf(a, alpha) * 0.5
    hi = lo * 4
    while sf(hi) > alpha and hi < lo * 1e8:
        hi *= 4
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if sf(mid) > alpha else (lo, mid)
    return hi


def simulated_thresholds(D: int, dof: int, trim: float, n: int = 200_000, seed: int = 0) -> dict:
    """The (1 - alpha) quantile of the robust u of a Gaussian background with dof informative dimensions in D
    (the others zero), through the same passes (untrained logit for the EM weights)."""
    g = torch.Generator().manual_seed(seed)
    Z = torch.zeros(1, n, D, dtype=torch.float64)
    Z[0, :, :dof] = torch.randn(n, dof, generator=g, dtype=torch.float64)
    u = TG.rx_image(Z, "em", lambda w: torch.log1p(w) - math.log(4), trim, 1).flatten()
    return {str(a): float(torch.quantile(u, 1 - a)) for a in ALPHAS}


def measures(rows, dof: int, sim: dict) -> dict:
    ur = torch.cat([r[0] for r in rows]); up = torch.cat([r[1] for r in rows])
    D = rows[0][2]
    r = {"positions": int(ur.numel()), "D": D, "dof": dof}
    for a in ALPHAS:                                         # the exact Gaussian law of each image (eigenvalues)
        fr = sum(int((row[0] * D > wchi2_isf(row[3], a)).sum()) for row in rows)
        fp = sum(int((row[1] * D > wchi2_isf(row[4], a)).sum()) for row in rows)
        r[f"FAR plain, eigen law @ {a:g}"] = fp / ur.numel()
        r[f"FAR robust, eigen law @ {a:g}"] = fr / ur.numel()
        r[f"effective dof (plain) @ {a:g}"] = float(torch.stack([row[4].sum() ** 2 / (row[4] ** 2).sum()
                                                                 for row in rows]).mean()) if a == ALPHAS[0] else None
        nus_r = [t_nu(row[3], row[0] * D) for row in rows]
        nus_p = [t_nu(row[4], row[1] * D) for row in rows]
        r[f"FAR robust, t law @ {a:g}"] = sum(int((row[0] * D > t_isf(row[3], nu, a)).sum())
                                              for row, nu in zip(rows, nus_r)) / ur.numel()
        r[f"FAR plain, t law @ {a:g}"] = sum(int((row[1] * D > t_isf(row[4], nu, a)).sum())
                                             for row, nu in zip(rows, nus_p)) / ur.numel()
        if a == ALPHAS[0]:
            fin = [x for x in nus_r if math.isfinite(x)]
            r["t nu (robust, median)"] = float(sorted(fin)[len(fin) // 2]) if fin else math.inf
    r = {k: v for k, v in r.items() if v is not None}
    for a in ALPHAS:
        t = chi2.isf(a, dof) / D
        r[f"FAR plain @ {a:g}"] = float((up > t).double().mean())
        r[f"FAR robust @ {a:g}"] = float((ur > t).double().mean())
        r[f"FAR robust, simulated factor @ {a:g}"] = float((ur > sim[str(a)]).double().mean())
    d2 = up * D
    for q in QS:
        k = min(d2.numel() - 1, int(q * d2.numel()))
        r[f"quantile ratio {q:g}"] = float(torch.kthvalue(d2, k + 1).values / chi2.ppf(q, dof))
    r["Mardia kurtosis ratio"] = float((d2 ** 2).mean() / (dof * (dof + 2)))
    return r


def untrained_like(net):
    """The same architecture with features, head and refinement at their start (zero): RX of the input."""
    import copy
    u = copy.deepcopy(net)
    with torch.no_grad():
        for mod in u.m.proj:
            for p in mod.parameters():
                p.zero_()
        for p in u.m.head.parameters():
            p.zero_()
        u.m.a0.zero_(); u.m.t.fill_(math.log(4))
    return u


def run_target(name, files, X, device, trim, sims, untrained: bool):
    per = []
    ref = None
    for i, p in enumerate(files):
        net = TG.load_weights(p, device)
        rows = distances(net, X, device)
        D = rows[0][2]
        if D not in sims:
            sims[D] = simulated_thresholds(D, D, trim)
        per.append(measures(rows, D, sims[D]))
        if untrained and i == 0:
            un = untrained_like(net)
            rows0 = distances(un, X, device)
            c = D - 12
            key = (D, c)
            if key not in sims:
                sims[key] = simulated_thresholds(D, c, trim)
            ref = measures(rows0, c, sims[key])
        print(f"{name} {Path(p).name}: done", flush=True)
    mean = {k: stt.mean(r[k] for r in per) for k in per[0] if isinstance(per[0][k], float)}
    mean.update(D=per[0]["D"], dof=per[0]["dof"])
    return {"trained (mean over models)": mean, "untrained": ref, "models": len(per)}


def run_hsi(root: Path) -> tuple[dict, list[str]]:
    """The 15 hyperspectral scenes, untrained GN-RX (robust passes) and RX of [x; 0] (plain), no labels used for the
    thresholds: false-alarm share on the background pixels and detection share of the anomalous pixels, per scene and
    mean, for the chi-square(dof), eigen (Gaussian) and t laws (nu from the kurtosis of the scene's own distances)."""
    import numpy as np
    import scipy.io as sio
    from gnrx.hsi import scenes
    R = {}
    for f in scenes(root, []):
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        c = X.shape[0]
        net = TG.GNRXNet(c, "gnrx", "em", d=4, trim=0.9, head_mode="center").double().eval()
        ur, up, D, lr, lp = distances(net, X[None].double(), "cpu", bs=1)[0]
        r = {}
        for name, u, lam in (("robust", ur, lr), ("plain", up, lp)):
            d2 = u * D
            nu = t_nu(lam, d2)
            r[f"nu {name}"] = nu
            for a in ALPHAS:
                for law, thr in (("chi2", chi2.isf(a, c)), ("eigen", wchi2_isf(lam, a)), ("t", t_isf(lam, nu, a))):
                    r[f"FAR {name} {law} @ {a:g}"] = float((d2[~y] > thr).double().mean())
                    r[f"Pd {name} {law} @ {a:g}"] = float((d2[y] > thr).double().mean())
        R[f"{f.parent.name}/{f.stem}"] = r
        print(f.stem, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if "@ 0.001" in k or "nu" in k},
              flush=True)
    L = ["", "## Hyperspectral scenes (untrained GN-RX: robust; RX of [x; 0]: plain), mean over the 15 scenes", "",
         "| Passes | law | FAR @ 1e-3 | Pd @ 1e-3 | FAR @ 1e-4 | Pd @ 1e-4 |", "|---|---|---|---|---|---|"]
    for name in ("robust", "plain"):
        for law in ("chi2", "eigen", "t"):
            v = [stt.mean(R[s][f"{m} {name} {law} @ {a:g}"] for s in R) for a in ALPHAS for m in ("FAR", "Pd")]
            L.append(f"| {name} | {law} | {v[0]:.2e} | {v[1]:.3f} | {v[2]:.2e} | {v[3]:.3f} |")
    nus = sorted(R[s]["nu robust"] for s in R)
    L.append(f"\nnu (robust) per scene: median {nus[len(nus) // 2]:.1f}, range {nus[0]:.1f}-{nus[-1]:.1f}")
    return R, L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mvtec-cal", default="")
    ap.add_argument("--mvtec-weights", default="")
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--ksdd2", default="")
    ap.add_argument("--ksdd2-weights", default="")
    ap.add_argument("--groups", nargs="+", default=["0"])
    ap.add_argument("--max-images", type=int, default=120, help="defect-free images per target at most")
    ap.add_argument("--hsi", default="", help="the hyperspectral scenes (Data/Real)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    t0 = time.time()
    R, sims = {}, {}
    if a.mvtec_cal:
        from gnrx.data.textures import load_set
        for t in a.categories:
            X, _, _ = load_set(Path(a.mvtec_cal) / t, "Validation")
            files = sorted(glob.glob(a.mvtec_weights.format(t=t)))
            R[f"MVTec {t}"] = run_target(t, files, X[:a.max_images], dev, 0.9, sims, True)
    if a.ksdd2:
        from postproc_eval import load_split
        va = load_split(a.ksdd2, "validation")
        clean = ~va["Y"].flatten(1).any(1)
        X = va["X"][clean][:a.max_images]
        for n in a.groups:
            files = sorted(glob.glob(a.ksdd2_weights.format(n=n)))
            R[f"KSDD2 N {n}"] = run_target(f"KSDD2 N {n}", files, X, dev, 0.9, sims, True)
    cols = [f"FAR plain @ {x:g}" for x in ALPHAS] + [f"FAR robust @ {x:g}" for x in ALPHAS] + \
           [f"FAR robust, simulated factor @ {x:g}" for x in ALPHAS] + \
           [f"FAR plain, eigen law @ {x:g}" for x in ALPHAS] + [f"FAR robust, eigen law @ {x:g}" for x in ALPHAS] + \
           [f"FAR plain, t law @ {x:g}" for x in ALPHAS] + [f"FAR robust, t law @ {x:g}" for x in ALPHAS] + \
           ["t nu (robust, median)", f"effective dof (plain) @ {ALPHAS[0]:g}"] + [f"quantile ratio {q:g}" for q in QS] + \
           ["Mardia kurtosis ratio"]
    L = ["# Gaussian background of the learned features? (defect-free images unseen by the models)", "",
         "u = d^2 / D against each image's own background; chi-square(D) thresholds; trained: mean over models; "
         "untrained: the same model with zero features (RX of the input; dof c). Target alpha 1e-3 and 1e-4.", "",
         "| Target | model | D / dof | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for k, v in R.items():
        for lab, r in (("trained", v["trained (mean over models)"]), ("untrained", v["untrained"])):
            if r:
                L.append(f"| {k} | {lab} | {r.get('D', '')} / {r.get('dof', '')} | " + " | ".join(
                    (f"{r[c]:.2e}" if c.startswith("FAR") else f"{r[c]:.2f}") if c in r else "--" for c in cols) + " |")
    H = {}
    if a.hsi:
        H, LH = run_hsi(Path(a.hsi))
        L += LH
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"results": R, "hsi": H, "simulated": {str(k): v for k, v in sims.items()},
                                                    "seconds": time.time() - t0}, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
