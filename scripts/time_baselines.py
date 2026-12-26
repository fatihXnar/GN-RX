"""Inference cost of the detectors with a pretrained backbone (PaDiM, PatchCore, EfficientAD-S) beside GN-RX, all on
one machine and with one procedure: parameters, GFLOP of one image
(torch.utils.flop_counter: convolutions and matrix products), ms per image at batch size 1 on the GPU and on one CPU
thread, float32, the mean of n calls after a warm-up.

Each detector is timed as it scores an image here, from the raw image to the map at the image size:
  PaDiM          ResNet-18 features of the image resized to its network input, 100 channels, one Gaussian per
                 position (inverse covariances of the fitted size), upsampling and Gaussian blur
  PatchCore      Wide-ResNet-50-2 patch features, nearest neighbour in a memory bank of 16,384 features (the size of
                 our fits; torch.cdist is not counted by the FLOP counter), upsampling and blur
  EfficientAD-S  teacher, student and autoencoder at 256 x 256 (KolektorSDD2: the whole image resized, and the three
                 square tiles of efficientad.py --tiles)
  GN-RX          the frozen model (time_ksdd2.build), context switch off at 256 x 256 and on for KolektorSDD2
Weights are random: the time does not depend on their values. Two inputs: a 256 x 256 RGB image (MVTec AD) and a
KolektorSDD2 image (232 x 640; PaDiM and PatchCore at 224 x 640 as ksdd2_zero.py; GN-RX in its 248 x 672 frame).
Writes <out>.json and <out>.md.
  python scripts/time_baselines.py --out runs/time_baselines_5090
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

import efficientad as EA
import time_ksdd2 as TK
import train_zero_baselines as Z
from gnrx.data.textures import gaussian_blur


def padim_fn(net_size, device):
    Z.NET_SIZE = net_size
    net = Z.PaDiMFeatures(pretrained=False).to(device).eval()
    idx = torch.randperm(448, generator=torch.Generator().manual_seed(0))[:100].to(device)
    with torch.no_grad():
        H, W = net(torch.zeros(1, 3, 64, 64, device=device)).shape[2:]
    d = 100
    mu = torch.zeros(H * W, d, device=device)
    cinv = torch.eye(d, device=device).expand(H * W, d, d).contiguous()

    def f(x):
        Z.NET_SIZE = net_size
        g = net(x)[:, idx]
        z = g.permute(2, 3, 0, 1).reshape(H * W, -1, d) - mu[:, None]
        m = ((z @ cinv) * z).sum(-1).reshape(H, W, -1).permute(2, 0, 1)
        m = F.interpolate(m.sqrt()[:, None], size=net_size, mode="bilinear", align_corners=False)[:, 0]
        m = gaussian_blur(m, 4.0)
        return F.interpolate(m[:, None], size=x.shape[2:], mode="area")[:, 0]
    return f, sum(p.numel() for p in net.parameters())


def patchcore_fn(net_size, device, bank_size=16384):
    Z.NET_SIZE = net_size
    net = Z.PatchCoreFeatures(pretrained=False).to(device).eval()
    bank = torch.randn(bank_size, net.dim, generator=torch.Generator().manual_seed(0)).to(device)

    def f(x):
        Z.NET_SIZE = net_size
        g = net(x)
        B, H, W, d = g.shape
        q = g.reshape(-1, d)
        m = torch.cat([torch.cdist(q[j:j + 8192], bank).min(1).values for j in range(0, len(q), 8192)])
        m = F.interpolate(m.view(B, 1, H, W), size=net_size, mode="bilinear", align_corners=False)[:, 0]
        m = gaussian_blur(m, 4.0)
        return F.interpolate(m[:, None], size=x.shape[2:], mode="area")[:, 0]
    return f, sum(p.numel() for p in net.parameters())


def effad_fn(device, tiles=False):
    t, s, ae = EA.pdn_small(EA.OUT).to(device).eval(), EA.pdn_small(2 * EA.OUT).to(device).eval(), EA.autoencoder().to(device).eval()
    m = EA.Model(t, s, ae, torch.zeros(1, EA.OUT, 1, 1, device=device), torch.ones(1, EA.OUT, 1, 1, device=device), tiles)
    m.q = (0.0, 1.0, 0.0, 1.0)

    def f(x):
        xt = EA.tiles_of(x) if tiles else x
        st, a_ = m.raw_maps(xt)
        mp = F.pad(0.5 * 0.1 * st + 0.5 * 0.1 * a_, (4, 4, 4, 4))
        mp = F.interpolate(mp[:, None], size=xt.shape[2:], mode="bilinear", align_corners=False)[:, 0]
        return EA.stitch(mp, *x.shape[2:]) if tiles else mp
    return f, sum(p.numel() for mod in (t, s, ae) for p in mod.parameters())


def gnrx_fn(frozen, device, size):
    net = TK.build(frozen, torch.device(device))
    return net.infer, net.n_parameters(), TK.image(torch.device(device), *size)


def cases(device, gnrx_256="--refine headg --context off",
          gnrx_ksdd2="--mixed --refine headg --pyramid 3 --dilate --img-topk 256 --epochs 200 --pack 2"):
    """(input, model, fn, parameters, x)."""
    out = []
    x256 = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(1)).to(device)
    xks = torch.rand(1, 3, 640, 232, generator=torch.Generator().manual_seed(1)).to(device)
    for label, x, ns in (("256 x 256", x256, (224, 224)), ("KolektorSDD2", xks, (640, 224))):
        f, p = padim_fn(ns, device); out.append((label, "PaDiM", f, p, x))
        f, p = patchcore_fn(ns, device); out.append((label, "PatchCore", f, p, x))
    f, p = effad_fn(device); out.append(("256 x 256", "EfficientAD-S", f, p, x256))
    out.append(("KolektorSDD2", "EfficientAD-S, resized", f, p, xks))
    f, p = effad_fn(device, tiles=True); out.append(("KolektorSDD2", "EfficientAD-S, tiles", f, p, xks))
    f, p, x = gnrx_fn(gnrx_256, device, (256, 256, 256, 256))
    out.append(("256 x 256", "GN-RX", f, p, x))
    f, p, x = gnrx_fn(gnrx_ksdd2, device, (TK.H, TK.W, TK.H_REAL, TK.W_REAL))
    out.append(("KolektorSDD2", "GN-RX", f, p, x))
    return out


def ms(fn, x, device, n, warm):
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
        if device == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    ap.add_argument("--n", type=int, nargs=2, default=[100, 10], help="timed calls on the GPU and on the CPU")
    ap.add_argument("--warm", type=int, nargs=2, default=[20, 2])
    ap.add_argument("--gnrx-256", default="--refine headg --context off",
                    help="train_gnrx.py options of GN-RX at 256 x 256 (after --final); the MVTec AD model of the paper "
                         "since 27 Nov: \"--refine headg --pyramid 4 --dilate --img-topk 256 --pack 2\"")
    ap.add_argument("--gnrx-ksdd2", default="--mixed --refine headg --pyramid 3 --dilate --img-topk 256 --epochs 200 --pack 2",
                    help="train_gnrx.py options of GN-RX on KolektorSDD2 (since 27 Nov: --pyramid 4)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    R = []
    for dev in a.devices:
        n, warm = (a.n[0], a.warm[0]) if dev == "cuda" else (a.n[1], a.warm[1])
        for label, model, fn, p, x in cases(dev, a.gnrx_256, a.gnrx_ksdd2):
            r = {"input": label, "model": model, "device": torch.cuda.get_device_name() if dev == "cuda" else "CPU, 1 thread",
                 "parameters": p, "ms per image": ms(fn, x, dev, n, warm)}
            if dev == "cpu" or "cuda" not in a.devices:
                from torch.utils.flop_counter import FlopCounterMode
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    fn(x)
                r["GFLOP"] = fc.get_total_flops() / 1e9
            R.append(r)
            print(f"{dev:4s} {label:13s} {model:24s} {r['ms per image']:9.2f} ms" + (f"  {r['GFLOP']:.2f} GFLOP" if "GFLOP" in r else ""), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"torch": torch.__version__, "results": R}, indent=1))
    rows = {}
    for r in R:
        k = (r["input"], r["model"])
        rows.setdefault(k, {"parameters": r["parameters"]})
        rows[k]["GPU" if "thread" not in r["device"] else "CPU"] = r["ms per image"]
        if "GFLOP" in r:
            rows[k]["GFLOP"] = r["GFLOP"]
    gpu = next((r["device"] for r in R if "thread" not in r["device"]), "-")
    L = [f"# Inference cost per image, batch 1, float32 (GPU: {gpu}; CPU: one thread)", "",
         "| Input | Model | Parameters | GFLOP | GPU ms | CPU ms |", "|---|---|---|---|---|---|"]
    for (inp, model), v in rows.items():
        L.append(f"| {inp} | {model} | {v['parameters']:,} | {v.get('GFLOP', float('nan')):.2f} | "
                 f"{v.get('GPU', float('nan')):.2f} | {v.get('CPU', float('nan')):.1f} |")
    L += ["", "PatchCore: the nearest-neighbour search (torch.cdist, bank of 16,384) is not in the GFLOP."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
