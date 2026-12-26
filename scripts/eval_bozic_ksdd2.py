"""The trained models of Bozic, Tabernik and Skocaj (mixed-segdec-net-comind2021, Computers in Industry 2021) on the
KolektorSDD2 test split, with the metrics of this project, so that GN-RX and their network are compared on the same
pixels and images.

Their code resizes every image to 232 x 640 (cv2.resize, colour as cv2 reads it) and outputs a segmentation map at
1/8 of that size and an image score from the classification head. Here:
  pixel AUPRC   their segmentation logits, bilinearly upsampled to each original image size, against the original
                masks (not dilated; the dilation of 15 px is a training device of theirs), all test pixels pooled
                (gnrx.evaluate.auprc, as for GN-RX on the real pixels)
  image AP      from their classification output (their metric) and, for reference, from the largest pixel score
  cost          parameters; ms per image at batch 1 on the GPU (after a warm-up, synchronized), input 232 x 640

Usage (from their repository folder, whose models.py is imported):
  python <code>/scripts/eval_bozic_ksdd2.py --repo . --results ../RESULTS/KSDD2 --data <KolektorSDD2> \
      --runs N_0 N_16 N_53 N_126 N_246 --out ../bozic_ksdd2_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnrx.evaluate import auprc  # noqa: E402

W_IN, H_IN = 232, 640


def test_ids(data: Path) -> list[str]:
    return sorted(p.stem for p in (data / "test").glob("*.png") if not p.stem.endswith("_GT"))


def evaluate(model, data: Path, ids, device) -> dict:
    s_pix, y_pix, s_img, s_max, y_img = [], [], [], [], []
    with torch.no_grad():
        for i in ids:
            img = cv2.imread(str(data / "test" / f"{i}.png"), cv2.IMREAD_COLOR)
            gt = cv2.imread(str(data / "test" / f"{i}_GT.png"), cv2.IMREAD_GRAYSCALE) > 0
            h, w = gt.shape
            x = cv2.resize(img, dsize=(W_IN, H_IN)).astype(np.float32) / 255.0
            x = torch.from_numpy(np.transpose(x, (2, 0, 1)))[None].to(device)
            pred, seg = model(x)
            seg = F.interpolate(seg.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu()
            s_pix.append(seg.flatten()); y_pix.append(torch.from_numpy(gt).flatten())
            s_img.append(float(pred.flatten()[0])); s_max.append(float(seg.max())); y_img.append(bool(gt.any()))
    yi = torch.tensor(y_img)
    return {"pixel AUPRC": auprc(torch.cat(s_pix), torch.cat(y_pix)),
            "image AP": auprc(torch.tensor(s_img), yi), "image AP (largest pixel score)": auprc(torch.tensor(s_max), yi),
            "test images": len(ids), "defective test images": int(yi.sum())}


def timing(model, device, n: int = 300, warm: int = 50) -> float:
    x = torch.rand(1, 3, H_IN, W_IN, device=device)
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--results", required=True, help="their RESULTS_PATH/KSDD2")
    ap.add_argument("--data", required=True, help="the KolektorSDD2 folder (train/, test/)")
    ap.add_argument("--runs", nargs="+", default=["N_0", "N_16", "N_53", "N_126", "N_246"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-all", action="store_true", help="exit with an error if a run has no model (reproduce.py)")
    a = ap.parse_args()
    missing = []
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from models import SegDecNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, ids, out = Path(a.data), test_ids(Path(a.data)), {}
    for run in a.runs:
        path = Path(a.results) / run / "models" / "final_state_dict.pth"
        if not path.exists():
            print(f"{run}: no {path}", flush=True)
            missing.append(f"{run}")
            continue
        model = SegDecNet(device, W_IN, H_IN, 3)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device).eval()
        model.set_gradient_multipliers(0)                # set by their training loop; forward needs it (no effect)
        r = evaluate(model, data, ids, device)
        r["parameters"] = sum(p.numel() for p in model.parameters())
        r["ms per image (batch 1, 232 x 640)"] = timing(model, device)
        r["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        out[run] = r
        print(run, json.dumps(r), flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))

    if missing and a.require_all:
        raise SystemExit(f"{len(missing)} runs without a model: {missing}")

if __name__ == "__main__":
    main()
