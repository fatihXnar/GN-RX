"""The segmentation networks of the synthetic benchmark (PW tiny, PW S, PW L, U-Net L; train_fair.py) on KolektorSDD2
with the official mixed-supervision splits. They answer one
question of the paper: on real defects, does a plain network of GN-RX's size or four times it match GN-RX?

Setting, as GN-RX's final runs (ksdd2_final.py) wherever a plain network allows it:
  data      the sets of make_ksdd2_sets.py --val 0 (full official training split), standardized with the training
            statistics; the mirrored border is input, the valid channel is not (as for GN-RX)
  labels    the pixel masks of split N (defect-free images always count as labeled): the images with a pixel label
            only. A plain network has no image loss, so the defective images without a mask are not used, and N = 0
            (no masks) cannot be trained at all; GN-RX uses their image labels
  loss      the pixel loss of GN-RX on the real pixels: (BCE + Dice) / 2 + 0.01 TV + the area hinge at 0.1
  batches   eight whole images, half with a defect (drawn from the masked ones) and half without, flips and 180-degree
            rotations (the shape-keeping transforms of train_gnrx.aug_k)
  length    12,300 steps of eight images, the steps of GN-RX's 200 balanced epochs; Adam 1e-3, gradient clipping 1
  scoring   the logit map on the real pixels: pixel AUPRC and AUROC, image AP with the largest value and with the
            mean of the 256 largest (GN-RX's image score), as ksdd2_zero.metrics
The official test split is read once per model; no setting was chosen on it. Results: <out>/seg<N>/KSDD2/
results_s<seed>.json, entries "Baseline: PW tiny N=<N>" and "Baseline: PW S N=<N>". Finished entries are skipped.
Example (from the Code folder):
  python scripts/pw_ksdd2.py --sets ../Data/Suite/real_full --out runs/pw_ksdd2 --splits 16 246 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import train_gnrx as TG
import train_packed as TP
from cnrx.losses import pixel_loss
from ksdd2_zero import metrics
from train_fair import build

MODELS = {"PW S": ("PW", 8), "PW tiny": ("PW", 4), "PW L": ("PW", 28), "U-Net L": ("UN", 22)}   # PW S first


def load(sets: Path, split: str, material: str = "KSDD2"):
    """Standardized image channels (n, c, H, W; RGB, or gray for KSDD), real pixels (n, H, W) bool, masks (n, H, W)
    uint8, and the official splits."""
    d = torch.load(sets / material / f"{split}.pt", weights_only=False)
    X = d["X"].float()
    mean, sd = d["train_mean"].float().view(1, -1, 1, 1), d["train_std"].float().view(1, -1, 1, 1)
    return ((X - mean) / sd)[:, :-1].contiguous(), X[:, -1] > 0.5, d["Y"], d.get("seg", {})


def batches(Y: torch.Tensor, labeled: torch.Tensor, steps: int, batch: int, seed: int) -> torch.Tensor:
    """(steps, batch) image indices: batch // 2 masked images with a defect and the rest without a defect."""
    yimg = Y.flatten(1).bool().any(1)
    pos, neg = (yimg & labeled).nonzero()[:, 0], (~yimg).nonzero()[:, 0]
    if len(pos) == 0:
        raise SystemExit("no defective image with a pixel mask in this split (N = 0 cannot train a plain network)")
    g = torch.Generator().manual_seed(seed)
    npos = batch // 2
    return torch.stack([torch.cat([pos[torch.randint(len(pos), (npos,), generator=g)],
                                   neg[torch.randint(len(neg), (batch - npos,), generator=g)]]) for _ in range(steps)])


def train(X, V, Y, labeled, model, seed, steps, batch, device):
    kind, width = model
    torch.manual_seed(seed)
    m = build(kind, X.shape[1], width).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    rows = batches(Y, labeled, steps, batch, seed)
    t0 = time.time()
    for step in range(steps):
        r = rows[step]
        x, v, y = X[r].to(device), V[r].to(device), Y[r].to(device).float()
        k = TG.aug_k(step, x)
        x, v, y = TP.dihedral(x, k), TP.dihedral(v, k), TP.dihedral(y, k)
        logit = m(x)[0]
        log_p = F.logsigmoid(logit)
        p = log_p.exp()
        lp = torch.where(v, log_p, torch.full_like(log_p, -30.0))     # padding: P fixed near 0, no gradient
        per = (pixel_loss(lp, y) + 0.01 * TG.tv2d_real(p, v)
               + F.relu(TG.area_share(p, v) - 0.10))
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if torch.isfinite(loss):
            opt.step()
    return m.eval(), time.time() - t0


@torch.no_grad()
def score(m, X, device, bs: int = 8):
    return torch.cat([m(X[i:i + bs].to(device))[0].float().cpu() for i in range(0, len(X), bs)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default="../Data/Suite/real_full")
    ap.add_argument("--material", default="KSDD2", help="the set folder: KSDD2, or KSDD (make_ksdd_sets.py, gray)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, nargs="+", default=[16, 246])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=["PW S", "PW tiny"], choices=list(MODELS))
    ap.add_argument("--steps", type=int, default=12300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sets = Path(a.sets)
    X, V, Y, seg = load(sets, "train", a.material)
    Xt, Vt, Yt, _ = load(sets, "test", a.material)
    for n in a.splits:
        if n not in seg:
            raise SystemExit(f"split {n}: not in the training set (official splits: {sorted(seg)})")
        if n == 0:
            raise SystemExit("N = 0: a plain network has no image loss, so it cannot train without masks")
    for name in a.models:                                # model by model: the first one finishes first
        for n in a.splits:
            out = Path(a.out) / f"seg{n}" / a.material
            out.mkdir(parents=True, exist_ok=True)
            for seed in a.seeds:
                f = out / f"results_s{seed}.json"
                R = json.loads(f.read_text()) if f.exists() else {}
                key = f"Baseline: {name} N={n}"
                if key in R:
                    continue
                m, t_train = train(X, V, Y, seg[n].bool(), MODELS[name], seed, a.steps, a.batch, a.device)
                t1 = time.time()
                s = score(m, Xt, a.device)
                r = metrics(s, Yt, Vt) | {"train seconds": t_train, "inference s per image": (time.time() - t1) / len(Xt),
                                          "parameters": sum(p.numel() for p in m.parameters()), "steps": a.steps,
                                          "masked defective images": int((seg[n].bool() & Y.flatten(1).bool().any(1)).sum())}
                R[key] = r
                f.write_text(json.dumps(R, indent=1))
                print(f"N={n} {name} s{seed}: pixel AUPRC {r['AUPRC']:.3f}, image AP {r['image AP (top256)']:.3f} "
                      f"({t_train / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
