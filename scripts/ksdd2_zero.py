"""PaDiM and PatchCore on KolektorSDD2 without labels (N = 0), scored with the metrics of this project (the
test split is read once).

Both are fitted on the defect-free images of the full official training split (sets of make_ksdd2_sets.py --val 0,
e.g. ../Data/Suite/real_full/KSDD2): the usual one-class setting, which uses the image labels only to pick the
normal images (GN-RX with N = 0 uses the image labels of all images). The settings are those of
scripts/train_zero_baselines.py (their papers), with one change for the long KolektorSDD2 images: the network input
keeps the aspect ratio (--net-size 224 640 for the padded 248 x 672 images) instead of a 224 x 224 square; the maps
are upsampled to the image as before. PatchCore takes at most --max-train images (seeded) because its bank of all
patches of 2,085 images does not fit a GPU of 12 GB; the coreset (10%, at most 16,384 patches)
is then chosen from them.

Metrics on the real pixels of the 1,004 test images (the padding is left out): pixel AUPRC and AUROC, and the
image AP with the image score = the largest value of the map (their papers), and the mean of the 256 largest (the
image score of GN-RX), both reported. Results: <out>/KSDD2/results_s<seed>.json with "Baseline: PaDiM 0%",
"Baseline: PaDiM shared 0%", "Baseline: PatchCore 0%". Finished entries are skipped.
Example: python scripts/ksdd2_zero.py --sets ../Data/Suite/real_full --out runs/ksdd2_zero --seeds 0 1 2 --device cuda
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
from pathlib import Path

import torch

import train_zero_baselines as Z
from gnrx.evaluate import auprc, auroc


def load(sets: Path, split: str, material: str = "KSDD2"):
    """RGB in [0, 1] (n, 3, H, W), real pixels, masks. Gray sets (make_ksdd_sets.py: gray + valid channel) are
    repeated to three channels, as RGB backbones need them."""
    d = torch.load(sets / material / f"{split}.pt", weights_only=False)
    X = d["X"]
    if X.shape[1] not in (2, 4):
        raise SystemExit("expected RGB or gray + valid channel (make_ksdd2_sets.py, make_ksdd_sets.py)")
    rgb = X[:, :-1].float() / (255.0 if X.dtype == torch.uint8 else 1.0)  # make_ksdd*_sets.py store uint8
    if rgb.shape[1] == 1:
        rgb = rgb.expand(-1, 3, -1, -1)
    if float(rgb.max()) > 1.0 + 1e-3:
        raise SystemExit("expected raw values in [0, 1] or uint8")
    return rgb.contiguous(), X[:, -1] > 0, d["Y"]


def metrics(s: torch.Tensor, Y: torch.Tensor, V: torch.Tensor) -> dict:
    s = s.float()
    pix_s, pix_y = s[V], (Y[V] > 0)
    img_y = (Y.flatten(1) > 0).any(1)
    flat = s.masked_fill(~V, float("-inf")).flatten(1)
    mx = flat.max(1).values
    top = flat.topk(min(256, int(V.flatten(1).sum(1).min())), dim=1).values.mean(1)
    return {"AUPRC": auprc(pix_s, pix_y), "AUROC": auroc(pix_s, pix_y),
            "image AP (max)": auprc(mx, img_y), "image AP (top256)": auprc(top, img_y),
            "image AUROC (max)": auroc(mx, img_y)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default="../Data/Suite/real_full")
    ap.add_argument("--material", default="KSDD2", help="the set folder: KSDD2, or KSDD (make_ksdd_sets.py, gray)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["padim", "patchcore"], choices=["padim", "patchcore"])
    ap.add_argument("--net-size", type=int, nargs=2, default=[224, 640], help="network input H W")
    ap.add_argument("--max-train", type=int, default=600, help="PatchCore: at most this many training images")
    ap.add_argument("--coreset-max", type=int, default=16384)
    ap.add_argument("--smoke", action="store_true", help="20 train / 20 test images, random backbone weights")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    Z.NET_SIZE = tuple(a.net_size)
    sets = Path(a.sets)
    Xtr, _, Ytr = load(sets, "train", a.material)
    Xte, Vte, Yte = load(sets, "test", a.material)
    normal = (Ytr.flatten(1) == 0).all(1)
    Xtr = Xtr[normal]
    if a.smoke:
        Xtr, Xte, Vte, Yte = Xtr[:20], Xte[:20], Vte[:20], Yte[:20]
    print(f"{a.material}: {len(Xtr)} defect-free training images, {len(Xte)} test images, net input {Z.NET_SIZE}",
          flush=True)
    out = Path(a.out) / a.material
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        f = out / f"results_s{seed}.json"
        R = json.loads(f.read_text()) if f.exists() else {}
        if "padim" in a.methods and "Baseline: PaDiM 0%" not in R:
            torch.manual_seed(seed)
            res = Z.padim(Xtr, Xte, seed, a.device, not a.smoke, batch=8)
            for name, (s, t_fit, t_inf, npar) in res.items():
                R[f"Baseline: {name} 0%"] = metrics(s, Yte, Vte) | {"fit seconds": t_fit, "inference s per image": t_inf,
                                                                   "parameters": npar, "net size": list(Z.NET_SIZE)}
            f.write_text(json.dumps(R, indent=1))
            print(f"s{seed} PaDiM: {R['Baseline: PaDiM 0%']['AUPRC']:.3f} / shared "
                  f"{R['Baseline: PaDiM shared 0%']['AUPRC']:.3f}", flush=True)
        if "patchcore" in a.methods and "Baseline: PatchCore 0%" not in R:
            g = torch.Generator().manual_seed(seed + 101)
            sub = torch.randperm(len(Xtr), generator=g)[:a.max_train]
            s, t_fit, t_inf, npar, nbank = Z.patchcore(Xtr[sub], Xte, seed, a.device, not a.smoke,
                                                      coreset_max=a.coreset_max, batch=8)
            R["Baseline: PatchCore 0%"] = metrics(s, Yte, Vte) | {"fit seconds": t_fit, "inference s per image": t_inf,
                                                                 "parameters": npar, "bank": nbank,
                                                                 "training images": int(len(sub)),
                                                                 "net size": list(Z.NET_SIZE)}
            f.write_text(json.dumps(R, indent=1))
            print(f"s{seed} PatchCore: {R['Baseline: PatchCore 0%']['AUPRC']:.3f}", flush=True)


if __name__ == "__main__":
    main()
