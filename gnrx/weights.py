"""Saved model weights of the baseline and reference models.

Layout: <out>/<Material>/weights/<model name>_s<seed>.pt, next to the results file of the same run.
Each file holds the model kind, its constructor arguments, the state dict, and any statistics the model needs at
test time (reference mean and covariance are buffers of CN-RX; Deep-RX keeps its latent RX statistics in "extra").

  from gnrx.weights import load_model
  m = load_model("runs/mixed_v2/supervised/Asphalt/weights/CN-RX_3_levels_10_s0.pt")   # eval mode, on the CPU
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import torch

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def weight_path(out: str | Path, material: str, name: str, seed: int) -> Path:
    slug = re.sub(r"[^A-Za-z0-9.+-]+", "_", name.replace("%", "")).strip("_")
    return Path(out) / material / "weights" / f"{slug}_s{seed}.pt"


def save_weights(path: str | Path, kind: str, args: dict, modules: dict, extra: dict | None = None,
                 half: bool = False) -> Path:
    """modules: {"model": module} or several, e.g. {"rec": ..., "dis": ...} for DRAEM. half=True stores floating
    tensors in float16 (DRAEM, 97M parameters). Written to a temporary file first, so a killed job leaves no
    half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def sd(m):
        return {k: (v.detach().half() if half and v.is_floating_point() else v.detach()).cpu()
                for k, v in m.state_dict().items()}
    blob = {"kind": kind, "args": args, "state": {n: sd(m) for n, m in modules.items()},
            "extra": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in (extra or {}).items()},
            "half": half, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__}
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)
    return path


def load_model(path: str | Path, device: str = "cpu"):
    """Rebuild a saved model in eval mode. Returns the module (CN-RX, PW, U-Net), a dict {"rec", "dis"} (DRAEM),
    or a dict {"vae", "mu0", "Cinv"} (Deep-RX). CN-RX, PW and U-Net carry crop_std (True: the model expects every
    crop standardized per channel, train_packed.crop_standardize)."""
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    blob = torch.load(path, map_location="cpu", weights_only=False)
    kind, args, st = blob["kind"], blob["args"], blob["state"]
    if kind in ("GNRXBase", "CNRX"):                    # "CNRX": the name before 26 Dec 2026
        from train_gnrx_base import GNRXBase
        m = GNRXBase(**args)
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
        m.crop_std = bool(blob["extra"].get("crop_std", False))   # trained on per-crop standardized crops
        return m.to(device).eval()
    if kind in ("PW", "UN", "PWRX"):
        from train_fair import build
        m = build(kind, args["in_channels"], args.get("width", 16))
        m.load_state_dict(st["model"])
        m.crop_std = bool(blob["extra"].get("crop_std", False))
        return m.to(device).eval()
    if kind == "DRAEM":
        from train_zero_baselines import DiscriminativeSubNetwork, ReconstructiveSubNetwork
        rec, dis = ReconstructiveSubNetwork(), DiscriminativeSubNetwork()
        rec.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["rec"].items()})
        dis.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["dis"].items()})
        return {"rec": rec.to(device).eval(), "dis": dis.to(device).eval()}
    if kind == "DeepRX":
        from train_zero_baselines import ConvVAE
        vae = ConvVAE(**args)
        vae.load_state_dict(st["model"])
        return {"vae": vae.to(device).eval(), "mu0": blob["extra"]["mu0"].to(device),
                "Cinv": blob["extra"]["Cinv"].to(device)}
    raise ValueError(f"unknown kind {kind}")
