"""CFAR binary masks for GN-RX and the baselines. Thresholding only: no model is trained or changed, nothing is chosen from test
data, and the threshold-free measures of the paper stay as they are.

Rules (fixed 29 Nov ~16:30, before any result):
* Targets: pixel false-alarm share alpha = 1e-3 and 1e-4; image false-alarm share beta = 0.05.
* Empirical CFAR (gnrx.cfar): for every detector and every trained model (seed), the threshold t on its own score map
  is the one that a share alpha of the real pixels of defect-free CALIBRATION images exceeds; the image threshold A is
  the largest-region area (8-connected, of the mask map > t) that a share beta of the calibration images exceeds.
  The calibration images are unseen by the scored model, and the same images, rule, alpha and beta serve every
  detector. On test: the mask map > t and the image decision "largest region > A", against the ground truth.
* MVTec AD textures (mvtec): calibration = MVTec_256/<texture>/validation.pt (the tenth of the defect-free training
  images held out from every model's training); test = the held-out half of the test images (MVTec_256_dev
  test.pt; a further, disclosed reading of that split). GN-RX: the wider-context finals of this machine; PaDiM and PatchCore refitted on train.pt (three seeds); EfficientAD-S: maps saved by efficientad.py
  --cal-sets (its own recipe; seeds as available).
* KolektorSDD2 (ksdd2): no unseen defect-free images exist for the finals (trained on the whole official training
  split), so GN-RX models of the development split are used (four fifths of the training images;
  seeds 0-2, N = 0, 53, 246): calibration = the defect-free validation images of that
  split; test = the official test split (first reading for these models). No baseline has development-split models,
  so GN-RX alone.
* Hyperspectral scenes (hsi): no defect-free images, so the analytic CFAR of classical RX: t = chi2.isf(alpha, dof)
  / D on u = d^2 / D, for classical RX (dof = D = c), the untrained GN-RX (robust background; dof = c, D = c + 12)
  and the untrained GN-RX with the input map m = 2c (dof = 2c, D = 2c + 12). Measures: the achieved false-alarm share
  on the background pixels and the detection share of the anomalous pixels, per scene, mean over the 15 scenes.
Measures per model: achieved pixel false-alarm share (all defect-free pixels; and on the defect-free images alone),
recall, precision, F1 and IoU of the defect pixels (pooled over the split), image false-alarm share and detection
share; the threshold-free pixel AUPRC of the same maps as a check. Rows: mean over the seeds, then over the targets.

  python scripts/cfar_eval.py mvtec --test-sets ../Data/Suite/real/MVTec_256_dev --cal-sets ../Data/Suite/real/MVTec_256 \\
      --gnrx "runs/wide_mvtec/gnrx/{t}/weights/*.pt" --baselines PaDiM PatchCore --seeds 0 1 2 \\
      --effad-maps runs/cfar_effad --out runs/cfar_mvtec
  python scripts/cfar_eval.py ksdd2 --target-dir ../Data/Suite/real/KSDD2 \\
      --weights "runs/b/seg{n}/KSDD2/weights/*.pt" --groups 0 53 246 --out runs/cfar_ksdd2
  python scripts/cfar_eval.py hsi --data ../Data/Real --out runs/cfar_hsi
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gnrx.cfar import cfar_report, chi2_threshold  # noqa: E402
from gnrx.evaluate import auprc  # noqa: E402

CATS = ["carpet", "grid", "leather", "tile", "wood"]
SHOW = ["pixel FAR", "pixel FAR, defect-free images", "recall", "precision", "F1", "IoU", "image FAR",
        "image detection"]


def mean_reports(reps: list[dict]) -> dict:
    """Mean of each measure over a list of {alpha: {measure: value}} (NaN-aware)."""
    out = {}
    for a in reps[0]:
        keys = [k for k in reps[0][a] if isinstance(reps[0][a][k], (int, float))]
        out[a] = {}
        for k in keys:
            v = [r[a][k] for r in reps if not (isinstance(r[a][k], float) and math.isnan(r[a][k]))]
            out[a][k] = float(np.mean(v)) if v else float("nan")
    return out


def table(rows: dict, alphas, beta: float, title: str, note: str) -> str:
    L = [f"# {title}", "", note, "",
         "| Detector | target alpha | AUPRC (check) | " + " | ".join(SHOW) + " |",
         "|---|---|---|" + "---|" * len(SHOW)]
    for name, r in rows.items():
        for a in alphas:
            m = r["cfar"][str(a)]
            L.append(f"| {name} | {a:g} | {r['AUPRC']:.3f} | " + " | ".join(
                ("--" if (isinstance(m.get(k), float) and math.isnan(m[k])) else
                 (f"{m[k]:.2e}" if "FAR" in k and k != "image FAR" else f"{m[k]:.3f}")) if k in m else "--"
                for k in SHOW) + " |")
    L += ["", f"Image decisions: largest 8-connected region of the mask > the area that a share {beta:g} of the "
          "calibration images exceeds (target image FAR = beta)."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- MVTec AD
def gnrx_maps(path: str, X: torch.Tensor, device) -> torch.Tensor:
    import train_gnrx as TG
    import train_packed as TP
    args = torch.load(path, weights_only=False, map_location="cpu")["args"]
    TP.ARCH.update(width=args.get("width", 8), d=args.get("d", 4))
    net = TG.load_weights(path, device)
    return TG.predict(net, X, device)[0].float()


def run_mvtec(a, device):
    from gnrx.data.textures import load_set
    import train_zero_baselines as Z
    per = {}                                      # detector -> [ {cfar, AUPRC} per (texture, seed) ] by texture
    for t in a.categories:
        te, ca = Path(a.test_sets) / t, Path(a.cal_sets) / t
        Xte, Yte, _ = load_set(te, "Test")
        Xca, _, _ = load_set(ca, "Validation")
        Y = Yte.bool()
        nca = len(Xca)

        def add(name, maps):
            cal, test = maps[:nca], maps[nca:]
            rep = cfar_report(cal, test, Y, a.alphas, a.beta)
            per.setdefault(name, {}).setdefault(t, []).append(
                {"cfar": rep, "AUPRC": auprc(test.flatten().double(), Y.flatten())})

        for p in sorted(glob.glob(a.gnrx.format(t=t))) if a.gnrx else []:
            add("GN-RX", gnrx_maps(p, torch.cat([Xca, Xte]), device))
            print(f"{t} GN-RX {Path(p).name}: done", flush=True)
        if a.baselines:
            Xtr_r, _, _ = load_set(te, "Train", standardize=False)
            Xte_r, _, _ = load_set(te, "Test", standardize=False)
            Xca_r, _, _ = load_set(ca, "Validation", standardize=False)
            Xall = torch.cat([Xca_r, Xte_r])
            for s in a.seeds:
                if "PaDiM" in a.baselines:
                    add("PaDiM", Z.padim(Xtr_r, Xall, s, device, True, batch=16)["PaDiM"][0].float())
                if "PatchCore" in a.baselines:
                    add("PatchCore", Z.patchcore(Xtr_r, Xall, s, device, True, batch=16)[0].float())
                print(f"{t} baselines seed {s}: done", flush=True)
        if a.effad_maps:
            for f in sorted(glob.glob(str(Path(a.effad_maps) / t / "maps_s*.pt"))):
                d = torch.load(f, weights_only=False)
                add("EfficientAD-S", torch.cat([d["cal"].float(), d["test"].float()]))
    return summarize(per)


def summarize(per: dict) -> dict:
    """{detector: {"cfar": mean over targets of the mean over seeds, "AUPRC": ..., "targets": {t: ...}, "models": n}}"""
    rows = {}
    for name, by_t in per.items():
        tm = {t: {"cfar": mean_reports([r["cfar"] for r in rs]), "AUPRC": float(np.mean([r["AUPRC"] for r in rs])),
                  "models": len(rs)} for t, rs in by_t.items()}
        rows[name] = {"cfar": mean_reports([v["cfar"] for v in tm.values()]),
                      "AUPRC": float(np.mean([v["AUPRC"] for v in tm.values()])), "targets": tm,
                      "models": sum(v["models"] for v in tm.values())}
    return rows


# ----------------------------------------------------------------------------------------------- KolektorSDD2
def run_ksdd2(a, device):
    from postproc_eval import load_split, logit_maps
    import train_gnrx as TG
    va, te = load_split(a.target_dir, "validation"), load_split(a.target_dir, "test")
    clean = ~va["Y"].flatten(1).any(1)
    Xc, Vc = va["X"][clean], va["V"][clean]
    print(f"KSDD2: {int(clean.sum())} defect-free calibration images, {len(te['X'])} test images", flush=True)
    per = {}
    for n in a.groups:
        for p in sorted(glob.glob(a.weights.format(n=n))):
            net = TG.load_weights(p, device)
            m = logit_maps(net, torch.cat([Xc, te["X"]]), device)
            cal, test = m[:len(Xc)], m[len(Xc):]
            rep = cfar_report(cal, test, te["Y"], a.alphas, a.beta, cal_valid=Vc, test_valid=te["V"])
            v = te["V"]
            per.setdefault(f"GN-RX, N = {n}", {}).setdefault("KSDD2", []).append(
                {"cfar": rep, "AUPRC": auprc(test[v].double(), te["Y"][v])})
            print(f"N {n} {Path(p).name}: done", flush=True)
    return summarize(per)


# ----------------------------------------------------------------------------------------------- hyperspectral
def hsi_u(X: torch.Tensor, kind: str, seed: int = 0):
    """(u = d^2 / D per pixel, dof, D) of one standardized scene X (c, H, W), float64."""
    import train_gnrx as TG
    import train_packed as TP
    c = X.shape[0]
    if kind == "RX":
        return TG.rx_image(X.flatten(1).t()[None], "plain").flatten(), c, c
    if kind == "GN-RX untrained":
        net = TG.GNRXNet(c, "gnrx", "em", d=4, trim=0.9, head_mode="center").double().eval()
        dof, D = c, c + 12
    else:                                          # "GN-RX untrained, m = 2c"
        b = TG.finish_args(TG.build_parser(sets_required=False).parse_args(
            TG.expand_presets(["--final", "--rff-map", str(2 * c)])))
        TP.ARCH.update(width=b.width, d=b.d)
        torch.manual_seed(seed)
        net = TG.build(c, b, seed).double().eval()
        dof, D = 2 * c, 2 * c + 12
    with torch.no_grad():
        ell = net(X[None]).flatten().double()
    a_, t_ = float(torch.exp(net.m.a0.detach())), float(net.m.t.detach())          # the untrained logit a log(1 + u) - t
    return torch.expm1((ell + t_) / a_), dof, D


def run_hsi(a):
    import scipy.io as sio
    from gnrx.hsi import scenes
    R = {}
    for f in scenes(Path(a.data), []):
        key = f"{f.parent.name}/{f.stem}"
        d = sio.loadmat(f)
        X = torch.from_numpy(d["data"].astype(np.float64)).permute(2, 0, 1)
        X = (X - X.mean((1, 2), keepdim=True)) / X.std((1, 2), keepdim=True).clamp(min=1e-6)
        y = torch.from_numpy(d["map"].ravel() > 0)
        R[key] = {}
        for kind in ("RX", "GN-RX untrained", "GN-RX untrained, m = 2c"):
            u, dof, D = hsi_u(X, kind)
            r = {}
            for al in a.alphas:
                t = chi2_threshold(al, dof, D)
                r[str(al)] = {"threshold": t, "pixel FAR": float((u[~y] > t).double().mean()),
                              "detection": float((u[y] > t).double().mean())}
            r["AUPRC"] = auprc(u, y)
            R[key][kind] = r
        print(key, " ".join(f"{k}: FAR {v[str(a.alphas[0])]['pixel FAR']:.2e}" for k, v in R[key].items()), flush=True)
    kinds = list(next(iter(R.values())))
    L = ["# Analytic CFAR (chi-square) on the 15 hyperspectral scenes", "",
         "Threshold u > chi2.isf(alpha, dof) / D, no calibration data; achieved false-alarm share on the background "
         "pixels and detection share of the anomalous pixels, mean over the scenes (median FAR in brackets).", "",
         "| Detector | target alpha | achieved FAR (mean) | achieved FAR (median) | detection | AUPRC (check) |",
         "|---|---|---|---|---|---|"]
    for k in kinds:
        for al in a.alphas:
            far = [R[s][k][str(al)]["pixel FAR"] for s in R]
            det = [R[s][k][str(al)]["detection"] for s in R]
            L.append(f"| {k} | {al:g} | {np.mean(far):.2e} | {np.median(far):.2e} | {np.mean(det):.3f} | "
                     f"{np.mean([R[s][k]['AUPRC'] for s in R]):.3f} |")
    return R, "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mvtec", "ksdd2", "hsi"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--alphas", type=float, nargs="+", default=[1e-3, 1e-4])
        p.add_argument("--beta", type=float, default=0.05)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "mvtec":
            p.add_argument("--test-sets", required=True)
            p.add_argument("--cal-sets", required=True)
            p.add_argument("--categories", nargs="+", default=CATS)
            p.add_argument("--gnrx", default="", help="weights template with {t}")
            p.add_argument("--baselines", nargs="*", default=[], choices=["PaDiM", "PatchCore"])
            p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
            p.add_argument("--effad-maps", default="")
        elif name == "ksdd2":
            p.add_argument("--target-dir", required=True)
            p.add_argument("--weights", required=True, help="template with {n}")
            p.add_argument("--groups", nargs="+", default=["0", "53", "246"])
        else:
            p.add_argument("--data", default="../Data/Real")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device(a.device)
    if a.cmd == "hsi":
        R, md = run_hsi(a)
    else:
        R = run_mvtec(a, dev) if a.cmd == "mvtec" else run_ksdd2(a, dev)
        title = ("Empirical CFAR on the MVTec AD textures (held-out half)" if a.cmd == "mvtec"
                 else "Empirical CFAR on KolektorSDD2 (development-split models, official test split)")
        md = table(R, a.alphas, a.beta, title,
                   "Thresholds from defect-free calibration images unseen by each model; the same rule for every "
                   "detector. Rows: mean over seeds, then over targets. FAR = false-alarm share (target alpha).")
    out.with_suffix(".json").write_text(json.dumps({"alphas": a.alphas, "beta": a.beta, "results": R,
                                                    "seconds": time.time() - t0}, indent=1))
    out.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
