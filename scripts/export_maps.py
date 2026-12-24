"""Score maps of saved models for the qualitative result figure of the paper (23 Nov 2026). Nothing is trained here:
every map comes from weights saved by the runs (GN-RX: train_gnrx.py --save-weights; PW and U-Net: train_packed.py).

Examples are chosen by a fixed rule, not by eye, and their indices are written next to the maps:
  KolektorSDD2  the first --ksdd2-defects test images whose defect covers at least 0.5% of the real pixels, and the
                first test image without a defect
Maps (logits before the sigmoid) of one seed:
  KolektorSDD2  the final frozen models of the splits --ksdd2-splits (ksdd2_final.py: <runs>/seg<N>/KSDD2/weights)
Writes <out>.npz (images as stored, masks, maps as float16) and <out>.json (names, indices, sources). The figure is
drawn from these files on any machine.
Example (from the Code folder):
  python scripts/export_maps.py --ksdd2-runs runs/final_ksdd2 --out runs/maps
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

import train_gnrx as TG

def pick_images(Y: torch.Tensor, V: torch.Tensor | None, n_defect: int, share: float = 0.005) -> list[int]:
    """The first n_defect images whose defect covers at least `share` of the real pixels, then the first without."""
    real = V.flatten(1).sum(1).float() if V is not None else torch.full((len(Y),), float(Y[0].numel()))
    frac = (Y > 0).flatten(1).sum(1).float() / real
    return (frac >= share).nonzero()[:n_defect, 0].tolist() + (frac == 0).nonzero()[:1, 0].tolist()


@torch.no_grad()
def gnrx_map(net, X, device):
    return TG.predict(net, X, device)[0].float()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ksdd2-sets", default="../Data/Suite/real_full")
    ap.add_argument("--ksdd2-runs", default="")
    ap.add_argument("--ksdd2-splits", type=int, nargs="+", default=[0, 246])
    ap.add_argument("--ksdd2-defects", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    arrays, meta = {}, {"seed": a.seed, "ksdd2": []}
    if a.ksdd2_runs:
        d = torch.load(Path(a.ksdd2_sets) / "KSDD2" / "test.pt", weights_only=False)     # images as stored
        Xr, Y = d["X"], d["Y"]
        V = Xr[:, -1].float() > 0.5                      # the last channel marks the real pixels
        mean, sd = d["train_mean"].float().view(1, -1, 1, 1), d["train_std"].float().view(1, -1, 1, 1)
        idx = pick_images(Y, V, a.ksdd2_defects)
        nets = {}
        for n in a.ksdd2_splits:
            wp = [w for w in sorted((Path(a.ksdd2_runs) / f"seg{n}" / "KSDD2" / "weights").glob("*.pt"))
                  if re.search(rf"_s{a.seed}\.pt$", w.name)]
            if wp:
                nets[f"GN-RX N={n}"] = TG.load_weights(wp[0], a.device)
        for i in idx:
            tag = f"ksdd2_{i}"
            arrays[f"{tag}__image"] = Xr[i, :-1].numpy()
            arrays[f"{tag}__valid"] = V[i].numpy()
            arrays[f"{tag}__mask"] = (Y[i] > 0).numpy()
            x = (Xr[i:i + 1].float() - mean) / sd        # standardized as in training (cnrx.data.textures.load_set)
            for name, net in nets.items():
                arrays[f"{tag}__{name}"] = gnrx_map(net, x, a.device)[0].numpy().astype(np.float16)
            meta["ksdd2"].append({"test index": i, "defect pixels": int((Y[i] > 0).sum()), "maps": list(nets)})
            print(f"{tag}: maps {list(nets)}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"written {out.with_suffix('.npz')} ({len(arrays)} arrays)")


if __name__ == "__main__":
    main()
