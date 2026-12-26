"""Image AUROC and pixel AUPRO of the saved MVTec AD texture models (step 9), the standard metrics of MVTec AD.

The training run (CN-RX_colab_part.ipynb, step 9) reports pixel AUPRC and AUROC. This script loads the saved weights
of the same models, recomputes their anomaly maps on the same test images, and adds:
  image AUROC   one score per image: the maximum of the anomaly map after a Gaussian blur (sigma 4 px), the same
                rule for every model (PatchCore and PaDiM blur with sigma 4 as well); an image is anomalous if its
                mask has any defect pixel
  pixel AUPRO   per-region overlap (Bergmann et al., CVPR 2019 / IJCV 2021): for each threshold, the mean over all
                connected defect regions of the share of the region above the threshold, against the false
                positive rate on the defect-free pixels; the area up to FPR 0.3, divided by 0.3
  pixel AUPRC   recomputed from the maps, as a check against the stored value (they must agree)
Models: GN-RX with simulated anomalies (the frozen model, train_gnrx.py --sa --save-weights in <runs>/gnrx; the first
result named "GN-RX ..." of each file), CN-RX with simulated anomalies, 10,000 and 3,000 steps (three seeds), DRAEM
(seed 0, saved weights), and PaDiM and PatchCore (refitted, three seeds; they have no training). A model without
results or weights is skipped. Results: <out>.json and <out>.md.
Example (Colab, after restoring runs/final_mvtec with its weights):
  python scripts/eval_mvtec_metrics.py --sets ../Data/Real/MVTec_256 --runs runs/final_mvtec --out runs/summary_mvtec_metrics
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from gnrx.data.textures import gaussian_blur, load_set
from gnrx.evaluate import auprc, auroc
from gnrx.weights import load_model
import train_gnrx_base as TC
import train_zero_baselines as Z

CATS = ["carpet", "grid", "leather", "tile", "wood"]
PRETRAINED = [True]                    # --no-pretrained: random ResNet-18 weights (offline tests only)
MODELS = {"GN-RX, sim. anomalies": ("gnrx", "GN-RX"),            # name: prefix of the result (the frozen options)
          "CN-RX, sim. anomalies, 10k steps": ("ae0", "CN-RX+SYN + recon p16 r0.6 clean (3 levels) 10000 steps 0%"),
          "CN-RX, sim. anomalies": ("ae0", "CN-RX+SYN + recon p16 r0.6 clean (3 levels) 0%"),
          "DRAEM": ("zero", "Baseline: DRAEM 0%"),
          "DRAEM, 700 epochs": ("zero", "Baseline: DRAEM 700ep 0%"),   # train_zero_baselines.py --draem-epochs 700
          "PaDiM": ("zero", "Baseline: PaDiM 0%"),
          "PatchCore": ("zero", "Baseline: PatchCore 0%")}


def aupro(maps: np.ndarray, masks: np.ndarray, max_fpr: float = 0.3, steps: int = 1000) -> float:
    """maps (n, H, W) float, masks (n, H, W) bool. Thresholds at quantiles of the defect-free pixels, so that the
    false positive rate runs from 0 to max_fpr in `steps` steps; PRO is linearly interpolated at max_fpr, and the
    trapezoid area is divided by max_fpr (Bergmann et al.)."""
    neg = np.sort(maps[~masks].ravel())
    regions = []
    for m, a in zip(maps, masks):
        lab, n = ndimage.label(a)
        regions += [np.sort(m[lab == r]) for r in range(1, n + 1)]
    if not regions or len(neg) == 0:
        return float("nan")
    q = np.linspace(1.0, 1.0 - 1.02 * max_fpr, steps + 1)            # a little past max_fpr, then interpolate
    ts = np.quantile(neg, np.clip(q, 0, 1))
    fpr = 1.0 - np.searchsorted(neg, ts, side="right") / len(neg)
    pro = np.array([np.mean([1.0 - np.searchsorted(r, t, side="right") / len(r) for r in regions]) for t in ts])
    fpr, pro = np.r_[0.0, fpr], np.r_[np.mean([np.mean(r > neg[-1]) for r in regions]), pro]
    keep = fpr <= max_fpr
    f_end = max_fpr
    p_end = np.interp(f_end, fpr, pro)
    f, p = np.r_[fpr[keep], f_end], np.r_[pro[keep], p_end]
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(p, f) / max_fpr)


def image_scores(maps: torch.Tensor) -> np.ndarray:
    return gaussian_blur(maps.float(), 4.0).flatten(1).max(1).values.numpy()


FLAT = [False]   # --flat (9 Dec 2026): the result folders sit directly under --runs (train_zero_baselines.py --out <runs>)


def base(runs: Path, part: str) -> Path:
    """The folder of a model family's results: runs/<part>, or runs itself with --flat."""
    return runs if FLAT[0] else runs / part


def stored(runs: Path, part: str, cat: str, seed: int, name: str):
    p = base(runs, part) / cat / f"results_s{seed}.json"
    r = json.loads(p.read_text()).get(name) if p.exists() else None
    return r if isinstance(r, dict) else None


@torch.no_grad()
def maps_for(label, runs, cat, seed, sets, dev):
    part, name = MODELS[label]
    folder = sets / cat
    if label == "PaDiM":
        Xtr, _, _ = load_set(folder, "Train", standardize=False)
        Xte, _, _ = load_set(folder, "Test", standardize=False)
        return Z.padim(Xtr, Xte, seed, dev, PRETRAINED[0], batch=16)["PaDiM"][0].float(), stored(runs, part, cat, seed, name)
    if label == "PatchCore":                     # refitted as PaDiM (no training, nothing saved)
        Xtr, _, _ = load_set(folder, "Train", standardize=False)
        Xte, _, _ = load_set(folder, "Test", standardize=False)
        return Z.patchcore(Xtr, Xte, seed, dev, PRETRAINED[0], batch=16)[0].float(), stored(runs, part, cat, seed, name)
    if part == "gnrx":                           # GN-RX: train_gnrx.py weights (gnrx.weights.weight_path)
        import train_gnrx as TG
        import train_packed as TP
        from gnrx.weights import weight_path
        p = base(runs, part) / cat / f"results_s{seed}.json"
        found = [k for k in (json.loads(p.read_text()) if p.exists() else {}) if k.startswith(name)]
        if not found:
            return None, None
        r = stored(runs, part, cat, seed, found[0])
        wp = weight_path(base(runs, part), cat, found[0], seed)
        if not wp.exists():
            return None, r
        args = torch.load(wp, weights_only=False, map_location="cpu")["args"]
        TP.ARCH.update(width=args.get("width", 8), d=args.get("d", 4))
        net = TG.load_weights(wp, dev)
        Xte, _, _ = load_set(folder, "Test")
        return TG.predict(net, Xte, dev)[0].float(), r
    r = stored(runs, part, cat, seed, name)
    if r is None or not r.get("weights"):
        return None, r
    w = base(runs, part) / Path(*r["weights"].replace("\\", "/").split("/"))
    if not w.exists():
        return None, r
    m = load_model(w, dev)
    if label.startswith("DRAEM"):
        Xte, _, _ = load_set(folder, "Test", standardize=False)
        out = []
        for i in range(0, len(Xte), 8):
            xb = Xte[i:i + 8].to(dev)
            o = m["dis"](torch.cat([m["rec"](xb), xb], 1))
            out.append((o[:, 1] - o[:, 0]).float().cpu())
        return torch.cat(out), r
    Xte, _, _ = load_set(folder, "Test")
    s, _ = TC.predict(m, Xte, dev)
    return s.float(), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="../Data/Real/MVTec_256")
    ap.add_argument("--runs", default="runs/final_mvtec")
    ap.add_argument("--out", default="runs/summary_mvtec_metrics")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arch", default="", help="encoder tag of the CN-RX names, e.g. '' (S), ' w8 d8' (tiny), ' w56 d8' (L)")
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--flat", action="store_true",
                    help="results directly under --runs (runs/<category>/results_s*.json), as train_zero_baselines.py "
                         "--out <runs> writes them (reproduce.py, DRAEM); default: runs/<family>/<category>")
    ap.add_argument("--no-pretrained", action="store_true", help="tests only: PaDiM with random ResNet-18 weights")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=None,
                    help="evaluate only these models (default: all; models without weights are skipped)")
    a = ap.parse_args()
    FLAT[0] = a.flat
    PRETRAINED[0] = not a.no_pretrained
    if a.arch:
        MODELS["CN-RX, sim. anomalies, 10k steps"] = ("ae0", f"CN-RX+SYN + recon p16 r0.6 clean (3 levels) 10000 steps{a.arch} 0%")
        MODELS["CN-RX, sim. anomalies"] = ("ae0", f"CN-RX+SYN + recon p16 r0.6 clean (3 levels){a.arch} 0%")
    sets, runs = Path(a.sets), Path(a.runs)
    res = {}
    for cat in a.categories:
        _, Y, _ = load_set(sets / cat, "Test", standardize=False)
        masks = Y.bool().numpy().reshape(len(Y), *Y.shape[-2:])
        img_y = masks.reshape(len(masks), -1).any(1)
        for label in (a.models or MODELS):
            for seed in a.seeds:                   # DRAEM: the seeds that were trained (one in final, three in pub)
                s, r = maps_for(label, runs, cat, seed, sets, a.device)
                if s is None:
                    print(f"{cat} {label} s{seed}: weights not found, skipped", flush=True)
                    continue
                s = s.reshape(masks.shape)
                rec = {"image AUROC": auroc(torch.from_numpy(image_scores(s)), torch.from_numpy(img_y)),
                       "pixel AUROC": auroc(s.flatten(), torch.from_numpy(masks).flatten()),
                       "pixel AUPRO": aupro(s.numpy(), masks),
                       "pixel AUPRC": auprc(s, torch.from_numpy(masks)),
                       "pixel AUPRC stored": None if r is None else r.get("AUPRC")}
                res.setdefault(label, {}).setdefault(cat, {})[seed] = rec
                print(f"{cat} {label} s{seed}: " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items() if v is not None),
                      flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["Image AUROC / pixel AUPRO per category (mean of the seeds), and the mean over the five textures "
             "(the JSON also holds the pixel AUPRC and, since 28 Nov, the pixel AUROC per run). "
             "Last column: largest difference of the recomputed to the stored pixel AUPRC (must be about 0).", "",
             "| Model | " + " | ".join(CATS) + " | mean | AUPRC check |", "|---|" + "---:|" * (len(CATS) + 2)]
    for label, d in res.items():
        cells, ia, pa, chk = [], [], [], []
        for c in CATS:
            v = list(d.get(c, {}).values())
            if not v:
                cells.append("-")
                continue
            i_, p_ = st.mean(x["image AUROC"] for x in v), st.mean(x["pixel AUPRO"] for x in v)
            ia.append(i_); pa.append(p_)
            chk += [abs(x["pixel AUPRC"] - x["pixel AUPRC stored"]) for x in v if x["pixel AUPRC stored"] is not None]
            cells.append(f"{i_:.3f} / {p_:.3f}")
        mean = f"{st.mean(ia):.3f} / {st.mean(pa):.3f}" if len(ia) == len(CATS) else "-"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean} | {max(chk) if chk else float('nan'):.1e} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
