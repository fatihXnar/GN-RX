"""CPU time per KolektorSDD2 image of GN-RX, the network of Bozic et al. and SuperSimpleNet: batch size 1, float32, one thread and all threads, the mean of n calls after a warm-up, the same
procedure for the three. Each model gets the input it uses on KolektorSDD2:
  GN-RX           the padded frame 672 x 248 with the valid-pixel channel (scripts/time_ksdd2.py), net.infer
  Bozic et al.    232 x 640 (their resize), SegDecNet of their repository (models.py), forward
  SuperSimpleNet  640 x 232 (ksdd2.get_default_resolution of their repository), eval forward with the anomaly map
                  (feature extractor, adaptor, discriminator, upsampled and blurred map)
Weights are not loaded: the time does not depend on their values (SuperSimpleNet: the WideResNet-50 backbone with
random weights instead of the ImageNet download). Parameters and GFLOP (torch.utils.flop_counter: convolutions and
matrix products) are recorded too.

  python scripts/time_ksdd2_cpu.py --frozen "--mixed --refine headg --pyramid 3 --dilate --img-topk 256 --epochs 200 --pack 2" \
      --bozic-repo ../ref_bozic/mixed-segdec-net-comind2021-master --ssn-repo ../ref_ssn/SuperSimpleNet-main \
      --threads 1 0 --out runs/time_ksdd2_cpu
--device cuda (9 Dec 2026, the 8 GB laptop): the same three models on the GPU instead (batch 1, float32, synchronized,
time_ksdd2.timing); --threads is then not used. Default cpu.
Writes <out>.json and <out>.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import torch  # noqa: E402

import time_ksdd2 as TK  # noqa: E402


def mean_ms(fn, x, n: int, warm: int) -> float:
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
    return 1000 * (time.perf_counter() - t0) / n


def gflop(fn, x) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return fc.get_total_flops() / 1e9


def bozic(repo: Path, dev=torch.device("cpu")):
    spec = importlib.util.spec_from_file_location("bozic_models", repo / "models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.SegDecNet(dev, 232, 640, 3).eval()
    net.set_gradient_multipliers(0)                      # set by their training loop; forward needs it (no effect)
    return net, torch.rand(1, 3, 640, 232)


def supersimplenet(repo: Path):
    import torchvision.models as tvm
    orig = tvm.wide_resnet50_2
    tvm.wide_resnet50_2 = lambda weights=None, **kw: orig(weights=None, **kw)    # no ImageNet download
    sys.path.insert(0, str(repo))
    try:
        from model.supersimplenet import SuperSimpleNet
        cfg = {"backbone": "wide_resnet50_2", "layers": ["layer2", "layer3"], "patch_size": 3, "noise": True,
               "adapt_cls_feat": False, "stop_grad": False, "noise_std": 0.015}
        net = SuperSimpleNet(image_size=(640, 232), config=cfg).eval()
    finally:
        sys.path.remove(str(repo))
        tvm.wide_resnet50_2 = orig
    return net, torch.rand(1, 3, 640, 232)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--bozic-repo", type=Path, required=True)
    ap.add_argument("--ssn-repo", type=Path, required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0], help="0: all cores")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--out", default="runs/time_ksdd2_cpu")
    ap.add_argument("--device", default="cpu", help="cpu (one thread / all threads) or cuda (GPU, synchronized)")
    a = ap.parse_args()
    cores = os.cpu_count() or 1
    dev = torch.device(a.device)
    gpu = dev.type == "cuda"
    gn = TK.build(a.frozen, dev)
    models = {"GN-RX": (gn.infer, TK.image(dev), gn.n_parameters()),
              "Bozic et al.": None, "SuperSimpleNet": None}
    bz, xb = bozic(a.bozic_repo, dev)
    models["Bozic et al."] = (bz.to(dev), xb.to(dev), sum(p.numel() for p in bz.parameters()))
    ss, xs = supersimplenet(a.ssn_repo)
    models["SuperSimpleNet"] = (ss.to(dev), xs.to(dev), sum(p.numel() for p in ss.parameters()))
    R = {"cpu": platform.processor() or platform.machine(), "cores": cores, "torch": torch.__version__,
         "device": torch.cuda.get_device_name(dev) if gpu else "cpu",
         "frozen": a.frozen, "n": a.n, "warm": a.warm, "models": {}}
    for name, (fn, x, npar) in models.items():
        R["models"][name] = {"input": " x ".join(map(str, x.shape)), "parameters": npar, "GFLOP": gflop(fn, x)}
    if gpu:                                              # one GPU column, the procedure of time_ksdd2.timing
        for name, (fn, x, _) in models.items():
            ms = TK.timing(fn, x, dev, max(a.n, 50), max(a.warm, 10))
            R["models"][name]["ms per image, GPU"] = ms
            print(f"{name:16s} GPU: {ms:9.2f} ms per image", flush=True)
    for t in ([] if gpu else a.threads):
        torch.set_num_threads(t or cores)
        for name, (fn, x, _) in models.items():
            ms = mean_ms(fn, x, a.n, a.warm)
            R["models"][name][f"ms per image, {t or cores} threads"] = ms
            print(f"{name:16s} {t or cores:2d} threads: {ms:9.1f} ms per image", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    cols = [k for k in next(iter(R["models"].values())) if k.startswith("ms per image")]
    what = f"GPU time per KolektorSDD2 image, batch 1, float32 ({R['device']}" if gpu else \
        f"CPU time per KolektorSDD2 image, batch 1, float32 ({R['cpu']}, {cores} logical cores"
    L = [f"# {what}, torch {R['torch']})",
         "", "| Model | Input | Parameters | GFLOP | " + " | ".join(cols) + " |", "|---" * (4 + len(cols)) + "|"]
    for name, r in R["models"].items():
        L.append(f"| {name} | {r['input']} | {r['parameters']:,} | {r['GFLOP']:.2f} | "
                 + " | ".join(f"{r[c]:.2f}" if gpu else f"{r[c]:.1f}" for c in cols) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"written {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
