"""Development / held-out split of a labeled test set, for sets whose validation split has no anomalies (MVTec AD:
only defect-free validation images).

From <src>/<material>/{train,test}.pt it writes <out>/<material>/:
  train.pt       the same training images
  validation.pt  the DEVELOPMENT half of the test images: the screens choose on it ("validation AUPRC")
  test.pt        the HELD-OUT half: read once, after the architecture is frozen
The split is fixed (seed 0) and stratified by defect type when the set records it (MVTec AD: "defect"); the
defect-free test images are split the same way. Example (fixed on 2026-11-14, before):

    python scripts/make_dev_split.py --src ../Data/Suite/real/MVTec_256 --out ../Data/Suite/real/MVTec_256_dev
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def split_indices(groups: torch.Tensor, share: float, seed: int):
    """(dev, held) index lists: per group, a random `share` of its images (at least one when it has two) to dev."""
    g = torch.Generator().manual_seed(seed)
    dev, held = [], []
    for k in sorted(set(groups.tolist())):
        idx = (groups == k).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        n = round(share * len(idx)) if len(idx) > 1 else 0
        n = max(n, 1) if len(idx) > 1 else n
        dev += idx[:n].tolist()
        held += idx[n:].tolist()
    return sorted(dev), sorted(held)


def subset(b: dict, idx) -> dict:
    out = {}
    n = len(b["X"])
    for k, v in b.items():
        out[k] = v[idx] if torch.is_tensor(v) and v.dim() > 0 and len(v) == n else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", type=float, default=0.5, help="share of each defect type for development")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    for d in sorted(p for p in src.iterdir() if (p / "test.pt").exists()):
        o = out / d.name
        o.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(d / "train.pt", o / "train.pt")
        b = torch.load(d / "test.pt", weights_only=False)
        groups = b["defect"] if "defect" in b else (b["Y"].flatten(1).sum(1) > 0).long()
        dev, held = split_indices(groups, a.share, a.seed)
        torch.save(dict(subset(b, dev), split="development"), o / "validation.pt")
        torch.save(dict(subset(b, held), split="held-out test"), o / "test.pt")
        info = {"source": str(d), "development": len(dev), "held-out": len(held), "seed": a.seed,
                "development images": dev, "held-out images": held}
        (o / "split.json").write_text(json.dumps(info, indent=1))
        print(f"{d.name}: {len(dev)} development, {len(held)} held-out test images", flush=True)


if __name__ == "__main__":
    main()
