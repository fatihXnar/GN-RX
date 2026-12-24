"""Time per image of GN-RX with M models (26 Nov 2026, the ensemble size as a parameter, default M = 1).

For M in --sizes: the median time of one image (batch 1, single precision, after warm-up) on the GPU, on one CPU
thread, and on the physical cores (--cpu-threads; hyperthreads are not used), in up to three ways:
  packed      train_gnrx.Ensemble: one pass with every convolution grouped over the M models
  sequential  M separate calls (on the GPU each call replays its recorded CUDA graph, as the single model)
  parallel    CPU only: the M models on M threads at once, one model each (an ensemble is embarrassingly parallel,
              while one model gains little from more threads)
The weights do not change the time, so the M models are copies of one saved model. Image size as KolektorSDD2 (the
paper's cost table): 1 x 248 x 672 (--shape).
  python scripts/ensemble_time.py --weights runs/.../seg246/KSDD2/weights/..._s0.pt --out runs/ens_time.json
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
import statistics as st  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402


def median_ms(fn, sync, reps: int, warm: int) -> float:
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(1000 * (time.perf_counter() - t0))
    return st.median(ts)


def physical_cores() -> int:
    """Physical CPU cores (hyperthreads give GN-RX little: a 16-core CPU runs at most 16 threads here)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except ImportError:
        pass
    import os
    return max(1, (os.cpu_count() or 2) // 2)


def input_channels(weights: str, image_channels: int = 0) -> tuple[int, int]:
    """(input channels, 1 if the model reads a valid-pixel channel else 0) of a saved GN-RX model: the image channels
    given (0: the model's own) plus its valid-pixel channel (26 Nov: the KolektorSDD2 models have one, so a
    3-channel input reached them as 2 image channels)."""
    import train_gnrx as TG
    b = torch.load(weights, weights_only=False, map_location="cpu")
    vc = int(bool(getattr(TG.load_weights(weights, "cpu"), "valid_channel", False)))
    c_img = image_channels or (int(b["channels"]) - vc)
    if c_img + vc != int(b["channels"]):
        raise SystemExit(f"the model reads {int(b['channels']) - vc} image channels, --shape gives {c_img}")
    return c_img + vc, vc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(range(1, 17)),
                    help="ensemble sizes M (default 1-16: up to one model per core of a 16-core CPU)")
    ap.add_argument("--shape", type=int, nargs=3, default=[0, 248, 672],
                    help="image channels (0: those of the saved model), height, width; a model with a valid-pixel "
                         "channel (KolektorSDD2) gets it added (all pixels real)")
    ap.add_argument("--gpu-reps", type=int, default=100)
    ap.add_argument("--cpu-reps", type=int, default=10)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--cpu-threads", type=int, nargs="+", default=[1, 0], help="CPU thread counts (0: the physical cores, not the hyperthreads)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import train_gnrx as TG
    c_in, vc = input_channels(a.weights, a.shape[0])
    out = {"weights": a.weights, "shape": a.shape, "input channels": c_in, "valid channel": bool(vc),
           "rows": [], "device": torch.cuda.get_device_name(0)
           if torch.cuda.is_available() else "cpu", "torch": torch.__version__}
    runs = [("cuda", 0)] if torch.cuda.is_available() else []
    runs += [] if a.no_cpu else [("cpu", k or physical_cores()) for k in a.cpu_threads]
    for dev, threads in runs:
        if dev == "cpu":
            torch.set_num_threads(threads)
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        x = torch.randn(1, c_in, *a.shape[1:], device=dev)
        if vc:
            x[:, -1] = 1.0                                # every pixel real
        reps, warm = (a.gpu_reps, 20) if dev == "cuda" else (a.cpu_reps, 2)
        for m in a.sizes:
            nets = [TG.load_weights(a.weights, dev) for _ in range(m)]
            ens = TG.Ensemble(nets)
            with torch.no_grad():
                packed = median_ms(lambda: ens.infer(x), sync, reps, warm)
                seq = median_ms(lambda: [n.infer(x) for n in nets], sync, reps, warm) if m > 1 else packed
                par = None
                if dev == "cpu" and m > 1:                 # torch releases the GIL inside its operators
                    pool = ThreadPoolExecutor(max_workers=m)
                    par = median_ms(lambda: list(pool.map(lambda n: n(x), nets)), sync, reps, warm)
                    pool.shutdown()
            row = {"device": dev, "threads": threads if dev == "cpu" else None, "M": m, "parameters": ens.parameter_count(), "packed ms": packed,
                   "sequential ms": seq, "parallel ms": par,
                   "best ms": min(v for v in (packed, seq, par) if v is not None)}
            out["rows"].append(row)
            print(f"{dev}{'' if dev == 'cuda' else f' {threads} threads'} M={m}: {row['parameters']:,} parameters, packed {packed:.2f} ms, sequential {seq:.2f} ms"
                  + (f", parallel on {m} threads {par:.2f} ms" if par is not None else ""), flush=True)
            nets = ens = None                                # free the models before the next M
            if dev == "cuda":
                torch.cuda.empty_cache()
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
