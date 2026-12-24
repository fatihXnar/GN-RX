"""Cost of GN-RX: parameters, inference time per image on a CPU (one thread, all threads) and on a GPU, and the time
of one training step. For the cost table of the paper (edge devices without a GPU: the one-thread column).

Untrained encoder with random projections and head (the time does not depend on the values); median of several
repeats after a warm-up. "reference" is the computation as written in the module text of train_gnrx.py
(train_gnrx.FAST = False); the default is the fused computation (GPU, training) and the blocked one (CPU,
inference). All three give the same logits up to rounding (tests/test_gnrx_screen.py), and the largest difference
measured here is recorded.

Examples (from the Code folder):
  python scripts/gnrx_cost.py --out runs/cost_gnrx                         # the model of the paper, CPU and GPU
  python scripts/gnrx_cost.py --head-mode linear --trim 0.95 --d 8 --out runs/cost_gnrx_linear
  python scripts/gnrx_cost.py --devices cpu --sizes 64 256 --out runs/cost_cpu
  python scripts/gnrx_cost.py --frozen "--refine headg" --sizes 64 128 256 384 768 --out runs/cost_frozen
Writes <out>.json and <out>.md.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import os
import platform
import statistics as st
import time

import torch
import torch.nn.functional as F

import train_gnrx as TG
import train_packed as TP


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, dev, repeats: int = 7, min_seconds: float = 0.2) -> float:
    """Median seconds of one call."""
    fn(); fn()
    sync(dev)
    t = time.perf_counter(); fn(); sync(dev)
    n = max(1, int(min_seconds / max(time.perf_counter() - t, 1e-6)))
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        sync(dev)
        ts.append((time.perf_counter() - t) / n)
    return st.median(ts)


def make(a, c: int, dev) -> "TG.GNRXNet":
    if getattr(a, "frozen", None) is not None:          # the model as train_gnrx.py builds it (refinement, switches)
        import shlex
        b = TG.finish_args(TG.build_parser(sets_required=False).parse_args(
            TG.expand_presets(["--final", *shlex.split(a.frozen)])))
        if b.context == "on":                         # --context on (train_gnrx.main sets it from the data)
            b.pyramid, b.dilate = TG.CONTEXT_PYRAMID, True
        TP.ARCH.update(width=b.width, d=b.d)
        net = TG.build(c, b, 0)
    else:
        TP.ARCH["d"] = a.d
        net = TG.GNRXNet(c, a.model, a.rx, d=a.d, trim=a.trim, em_steps=a.em_steps, head_mode=a.head_mode,
                         gate=a.gate, act=getattr(a, "act", "gelu"))
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in list(net.m.proj.parameters()) + (list(net.m.head.parameters()) if hasattr(net.m, "head") else []):
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return net.to(dev).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frozen", default=None,
                    help="train_gnrx.py options of the model after --final (e.g. \"--refine headg --pyramid 3 "
                         "--dilate\"); replaces the options below")
    ap.add_argument("--model", default="gnrx")
    ap.add_argument("--rx", default="em")
    ap.add_argument("--head-mode", default="center")
    ap.add_argument("--trim", type=float, default=0.9)
    ap.add_argument("--em-steps", type=int, default=1)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--gate", type=float, default=0.0, help="contrast gate (train_gnrx --gate)")
    ap.add_argument("--act", default="gelu", choices=["gelu", "relu", "silu", "mix"], help="encoder activation")
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 256, 768])
    ap.add_argument("--devices", nargs="+", default=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0], help="CPU thread counts; 0: all cores")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--step-size", type=int, default=64,
                    help="side of the 4 crops of the timed training step (128 for --pyramid 4)")
    ap.add_argument("--out", default="runs/cost_gnrx")
    a = ap.parse_args()
    c, cores = a.channels, os.cpu_count() or 1
    rows, R = [], {"args": vars(a), "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
                   "cores": cores, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    net = make(a, c, torch.device("cpu"))
    R["parameters"] = net.n_parameters()
    R["feature channels"], R["RX dimension"] = net.m.df, c + net.m.df
    settings = [("cpu", t or cores) for t in a.threads if "cpu" in a.devices] + [("cuda", 0) for d in a.devices if d == "cuda"]
    for dname, threads in settings:
        dev = torch.device(dname)
        if threads:
            torch.set_num_threads(threads)
        net = make(a, c, dev)
        label = f"CPU, {threads} thread{'s' if threads > 1 else ''}" if dname == "cpu" else f"GPU ({R['gpu']})"
        for S in a.sizes:
            B = max(1, min(50, int(50 * (64 / S) ** 2))) if dname == "cuda" or S <= 64 else 1
            x = torch.randn(B, c, S, S, generator=torch.Generator().manual_seed(1)).to(dev)
            r = {"device": label, "size": S, "batch": B}
            with torch.no_grad():
                TG.FAST[0] = True
                r["ms per image"] = 1000 * timeit(lambda: net.infer(x), dev) / B
                r["encoder ms per image"] = 1000 * timeit(lambda: net.feats(x), dev) / B
                y = net.infer(x)
                if not a.no_reference:
                    TG.FAST[0] = False
                    r["reference ms per image"] = 1000 * timeit(lambda: net(x), dev) / B
                    r["max logit difference to the reference"] = float((net(x) - y).abs().max())
                    TG.FAST[0] = True
            r["megapixels per second"] = S * S / 1e6 / (r["ms per image"] / 1000)
            rows.append(r)
            print(f"{label:28s} {S:4d} px: {r['ms per image']:8.2f} ms per image"
                  + (f" (reference {r['reference ms per image']:.2f}, x{r['reference ms per image'] / r['ms per image']:.1f})"
                     if "reference ms per image" in r else ""), flush=True)
        # one training step: 4 labeled crops of k x k (k = --step-size; 64, or 128 for the 4-scale context, whose
        # coarsest level needs more than 64 px), the losses of train_gnrx without the decoder pass
        k = a.step_size
        x = torch.randn(4, c, k, k, generator=torch.Generator().manual_seed(2)).to(dev)
        y = (torch.rand(4, k, k, generator=torch.Generator().manual_seed(3)) < 0.03).float().to(dev)
        skey = f"training step ms (4 labeled crops of {k} x {k})"
        net.train()
        opt = torch.optim.Adam(net.parameters(), 1e-3)

        def step():
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net(x).view(4, k, k), y).backward()
            opt.step()
        r = {"device": label, skey: 1000 * timeit(step, dev)}
        if not a.no_reference:
            TG.FAST[0] = False
            r["reference training step ms"] = 1000 * timeit(step, dev)
            TG.FAST[0] = True
        rows.append(r)
        print(f"{label:28s} training step {r[skey]:.2f} ms", flush=True)
    R["rows"] = rows
    out = _Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    L = [f"# Cost of GN-RX ({a.model}, {a.rx} RX, head {a.head_mode}, trim {a.trim:g}, d {a.d}, gate {a.gate:g}, act {a.act})", "",
         f"Parameters: {R['parameters']:,}; RX dimension {R['RX dimension']}. CPU: {R['cpu']} ({cores} logical cores); "
         f"GPU: {R['gpu']}; torch {R['torch']}.", "",
         "| Device | Image | Batch | ms per image | Encoder share | Megapixels per second | Reference ms | Speed-up | Max logit difference |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "size" not in r:
            continue
        ref = r.get("reference ms per image")
        L.append(f"| {r['device']} | {r['size']} x {r['size']} | {r['batch']} | {r['ms per image']:.2f} | "
                 f"{r['encoder ms per image'] / r['ms per image']:.0%} | {r['megapixels per second']:.2f} | "
                 + (f"{ref:.2f} | x{ref / r['ms per image']:.1f} | {r['max logit difference to the reference']:.1e} |" if ref else " | | |"))
    L += ["", f"| Device | Training step ms (4 crops of {a.step_size} x {a.step_size}) | Reference ms |", "|---|---|---|"]
    for r in rows:
        if "size" not in r:
            L.append(f"| {r['device']} | {r[f'training step ms (4 labeled crops of {a.step_size} x {a.step_size})']:.2f} | "
                     f"{r.get('reference training step ms', float('nan')):.2f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"written {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
