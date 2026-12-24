"""Time per KolektorSDD2 image of GN-RX at batch size 1, measured exactly as scripts/eval_bozic_ksdd2.py measures the
network of Bozic et al. (timing(): 50 warm-up calls, then the mean of 300 calls, synchronized on the GPU), so that
the cost table compares the two on the same GPU with the same procedure. Also the parameters and the computation
(GFLOP, torch.utils.flop_counter: matrix products and convolutions) of one image.

GN-RX input: one padded image (3 channels + the valid-pixel channel), 672 x 248 (height x width, the frame of
make_ksdd2_sets.py), real pixels 640 x 232 in the middle (the time does not depend on the values; untrained weights
with random projections and head, as scripts/gnrx_cost.py). Two numbers: net.infer (the CUDA graph of inference, the
deployed path) and the plain call (no graph).

  python scripts/time_ksdd2.py --frozen "--mixed --refine headg --pyramid 3 --dilate --img-topk 256 --epochs 200 --pack 2" --out runs/time_ksdd2
--frozen: the train_gnrx.py options of the frozen model (after --final). Writes <out>.json.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import torch  # noqa: E402

import train_gnrx as TG  # noqa: E402
import train_packed as TP  # noqa: E402

H, W, H_REAL, W_REAL = 672, 248, 640, 232


def build(frozen: str, device) -> "TG.GNRXNet":
    """The frozen model (untrained, random projections and head) with a valid-pixel channel."""
    a = TG.finish_args(TG.build_parser(sets_required=False).parse_args(TG.expand_presets(["--final", *shlex.split(frozen)])))
    a.valid_channel = True
    if a.context == "on":                               # --context on (train_gnrx.main sets it from the data)
        a.pyramid, a.dilate = TG.CONTEXT_PYRAMID, True
    TP.ARCH.update(width=a.width, d=a.d)
    net = TG.build(4, a, 0)                              # 3 image channels + the valid channel
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in list(net.m.proj.parameters()) + list(net.m.head.parameters()):
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return net.to(device).eval()


def image(device, h: int = H, w: int = W, hr: int = H_REAL, wr: int = W_REAL) -> torch.Tensor:
    x = torch.randn(1, 4, h, w, generator=torch.Generator().manual_seed(1))
    x[:, 3] = 0.0
    y0, x0 = (h - hr) // 2, (w - wr) // 2
    x[:, 3, y0:y0 + hr, x0:x0 + wr] = 1.0
    return x.to(device)


def timing(fn, x, device, n: int = 300, warm: int = 50) -> float:
    """ms per call, as eval_bozic_ksdd2.timing."""
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def gflop(net, x) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x)
    return fc.get_total_flops() / 1e9


def measure(frozen: str, device: str, n: int = 300, warm: int = 50, size=(H, W, H_REAL, W_REAL)) -> dict:
    dev = torch.device(device)
    net, x = build(frozen, dev), image(dev, *size)
    r = {"frozen": frozen, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
         "input": f"{size[0]} x {size[1]} (real {size[2]} x {size[3]}), batch 1", "parameters": net.n_parameters(),
         "GFLOP": gflop(net, x), "torch": torch.__version__,
         "ms per image (infer)": timing(net.infer, x, dev, n, warm),
         "ms per image (plain call)": timing(net, x, dev, n, warm)}
    if dev.type == "cpu":
        r["threads"] = torch.get_num_threads()
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warm", type=int, default=50)
    ap.add_argument("--out", default="runs/time_ksdd2")
    a = ap.parse_args()
    r = measure(a.frozen, a.device, a.n, a.warm)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).with_suffix(".json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
