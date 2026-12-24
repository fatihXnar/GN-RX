"""SuperSimpleNet (Rolih et al., ICPR 2024 / JIMS 2025; its public repository) retrained on KolektorSDD2 with its own
code and its published mixed-supervision settings (run_sup in its train.py: WideResNet-50 pretrained on ImageNet,
layers 2 and 3, batch 32, 300 epochs, its learning rates, flips, distance transform (3, 2), dilation 7, Perlin
threshold 0.6, 0.2 for N = 0), one official split N and one seed per call.

Two changes, neither of which touches the model or its training:
  * its interim test evaluations (every 4 epochs; they only log) are not run, so the test split is not read during
    training; the model at the end of training is saved, as in its code;
  * anomalib 0.7, which it imports for a few enums, image reading and metrics, is replaced by scripts/ssn_shim
    (anomalib 0.7 pins torch 2.1, which does not run under Python 3.13).
The test split is scored once afterwards by eval_ssn_ksdd2.py with the metrics of this project.

--batch b --accum k (30 Nov; for a GPU too small for its batch of 32, e.g. 12 GB: about 10 GB at a batch of 8): k
micro-batches of b images are accumulated into one optimizer step (b * k = 32), so the number and the size of the
updates follow its schedule. The gradient is the mean of the k micro-batch gradients, clipped once (its norm 1) before
the step. Not identical to its batch of 32: the batch norms of its heads see b images, and its loss averages over the
pixels of each micro-batch. Reported as "retrained with gradient accumulation".

  python scripts/train_ssn_ksdd2.py --repo ../ref_ssn/SuperSimpleNet-main --data ../Data/Real \
      --n 16 --run 1 --out ../ref_ssn/RESULTS
--data: the folder that holds KolektorSDD2/ (train/, test/, split_weakly_<N>.pyb). Seed of run r: 456654 + r - 1
(456654: its published seed). Writes <out>/N_<n>_r<r>/weights.pt (without the frozen backbone, as its save_model),
config.json and train.json (time, epochs).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

SEED0 = 456654


class Accumulate:
    """Wraps its optimizer for k-fold gradient accumulation inside its unchanged train(): zero_grad only before the
    first micro-batch of a group, step only after the last; clip() (installed as torch.nn.utils.clip_grad_norm_ while
    training) averages the summed gradients (/ k) and clips them once, before that step, and is a no-op otherwise."""

    def __init__(self, opt, k: int, clip):
        self.opt, self.k, self.i, self._clip = opt, k, 0, clip

    def last(self) -> bool:
        return self.i % self.k == self.k - 1

    def zero_grad(self, *args, **kw):
        if self.i % self.k == 0:
            self.opt.zero_grad(*args, **kw)

    def clip(self, params, max_norm, *args, **kw):
        import torch
        params = [p for p in params if p.grad is not None] if not isinstance(params, torch.Tensor) else [params]
        if not self.last():
            return torch.zeros(())
        for p in params:
            p.grad.div_(self.k)
        return self._clip(params, max_norm, *args, **kw)

    def step(self, *args, **kw):
        if self.last():
            self.opt.step(*args, **kw)
        self.i += 1

    def __getattr__(self, name):
        return getattr(self.opt, name)


def published_config(n: int, run: int, data: Path, out: Path) -> dict:
    """run_sup of its train.py, KolektorSDD2 branch, with the ratio N and the seed of the run."""
    config = {
        "wandb_project": "ssn", "datasets_folder": data, "num_workers": 1, "setup_name": "superSimpleNet",
        "dt": (3, 2), "dilate": 7, "backbone": "wide_resnet50_2", "layers": ["layer2", "layer3"], "patch_size": 3,
        "noise": True, "perlin": True, "no_anomaly": "empty", "bad": True, "overlap": False, "adapt_cls_feat": False,
        "noise_std": 0.015, "perlin_thr": 0.6, "seed": SEED0 + run - 1, "batch": 32, "epochs": 300, "flips": True,
        "seg_lr": 0.0002, "dec_lr": 0.0002, "adapt_lr": 0.0001, "gamma": 0.4, "stop_grad": False, "clip_grad": True,
        "eval_step_size": 4, "results_save_path": out,
    }
    config["ratio"] = n
    if float(config["ratio"]) == 0:
        config["perlin_thr"] = 0.2
    config["dataset"], config["category"], config["name"] = "ksdd2", "ksdd2", "ksdd2_superSimpleNet"
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="the SuperSimpleNet repository folder (train.py, model/, datamodules/)")
    ap.add_argument("--data", required=True, help="folder holding KolektorSDD2/")
    ap.add_argument("--n", type=int, required=True, choices=[0, 16, 53, 126, 246])
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=0, help="only for a smoke test (default: the published 300)")
    ap.add_argument("--batch", type=int, default=0, help="micro-batch with --accum, else only for a smoke test "
                    "(default: the published 32)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (batch x accum = 32)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ssn_shim"))
    sys.path.insert(0, str(Path(a.repo).resolve()))
    import torch
    import train as T                                  # its train.py
    from datamodules.base import Supervision
    from datamodules import ksdd2
    from datamodules.ksdd2 import KSDD2, NumSegmented
    from model.supersimplenet import SuperSimpleNet
    from pytorch_lightning import seed_everything

    T.test = lambda **kw: {}                           # its interim evaluations only log: not run (no test reads)
    out = Path(a.out) / f"N_{a.n}_r{a.run}"
    if (out / "weights.pt").exists():
        print(f"{out}: exists, skipped", flush=True)
        return
    config = published_config(a.n, a.run, Path(a.data), Path(a.out))
    if a.epochs:
        config["epochs"] = a.epochs
        config["eval_step_size"] = min(config["eval_step_size"], a.epochs)   # its train() needs one (no-op) evaluation
    if a.batch:
        config["batch"] = a.batch
    if a.accum > 1 and config["batch"] * a.accum != 32 and not a.epochs:
        raise SystemExit(f"--batch {config['batch']} x --accum {a.accum} must be the published batch of 32")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(config["seed"], workers=True)       # as its main_ksdd2
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = SuperSimpleNet(image_size=ksdd2.get_default_resolution(), config=config)
    dm = KSDD2(root=Path(config["datasets_folder"]) / "KolektorSDD2", supervision=Supervision.MIXED_SUPERVISION,
               image_size=ksdd2.get_default_resolution(), train_batch_size=config["batch"],
               eval_batch_size=config["batch"], num_workers=config["num_workers"],
               num_segmented=NumSegmented(config["ratio"]), seed=config["seed"], flips=config["flips"],
               dt=config["dt"], dilate=config["dilate"])
    dm.setup()
    acc = None
    if a.accum > 1:                                    # its train() unchanged; optimizer and clipping wrapped
        get_opt, real_clip = model.get_optimizers, torch.nn.utils.clip_grad_norm_

        def wrapped():
            nonlocal acc
            opt, sched = get_opt()
            acc = Accumulate(opt, a.accum, real_clip)
            return acc, sched
        model.get_optimizers = wrapped
        torch.nn.utils.clip_grad_norm_ = lambda params, max_norm, *x, **kw: acc.clip(params, max_norm, *x, **kw)
    t0 = time.time()
    T.train(model=model, epochs=config["epochs"], datamodule=dm, device=device, image_metrics={}, pixel_metrics={},
            clip_grad=config["clip_grad"], eval_step_size=config["eval_step_size"])
    secs = time.time() - t0
    cfg = copy.deepcopy(config)                        # before the weights: weights.pt marks a finished run (above)
    cfg["datasets_folder"], cfg["results_save_path"] = str(cfg["datasets_folder"]), str(cfg["results_save_path"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    model.save_model(out)
    (out / "train.json").write_text(json.dumps({"train seconds": secs, "epochs": config["epochs"],
                                                "micro-batch": config["batch"], "accumulation": a.accum,
                                                "optimizer steps": acc.i // a.accum if acc else None, "device":
                                                torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                                                "torch": torch.__version__}, indent=1))
    print(f"N_{a.n}_r{a.run}: trained in {secs / 60:.1f} min, saved to {out}", flush=True)


if __name__ == "__main__":
    main()
