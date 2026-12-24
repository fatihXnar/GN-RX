"""SuperSimpleNet models trained by train_ssn_ksdd2.py on the KolektorSDD2 test split, with the metrics of this
project, as eval_bozic_ksdd2.py for the network of Bozic et al.

Its preprocessing (albumentations Resize to 640 x 232 (h x w), ImageNet normalization; the image read as RGB) and its
inference output: the anomaly map (logits of the segmentation head on the 1/4 feature grid, upscaled to 640 x 232 and
blurred with sigma 4, as its AnomalyMapGenerator) and the image score (logit of its classification head). Here:
  pixel AUPRC   the map bilinearly resized to each original image size, against the original masks, all test pixels
                pooled (cnrx.evaluate.auprc, as for GN-RX)
  image AP      from its image score (its metric) and, for reference, from the largest map value
  cost          parameters (all, and without the frozen backbone); ms per image at batch 1 on the GPU

  python scripts/eval_ssn_ksdd2.py --repo ../ref_ssn/SuperSimpleNet-main --results ../ref_ssn/RESULTS \
      --data ../Data/Real/KolektorSDD2 --out ../ref_ssn/ssn_ksdd2_eval3.json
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
from cnrx.evaluate import auprc  # noqa: E402

H_IN, W_IN = 640, 232
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def test_ids(data: Path) -> list[str]:
    return sorted(p.stem for p in (data / "test").glob("*.png") if not p.stem.endswith("_GT"))


def preprocess(path: Path) -> torch.Tensor:
    """As its eval transform: RGB, A.Resize(640, 232) (cv2 bilinear), A.Normalize (ImageNet, max pixel 255)."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    x = cv2.resize(img, dsize=(W_IN, H_IN), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)).copy())[None]


def evaluate(model, data: Path, ids, device) -> dict:
    s_pix, y_pix, s_img, s_max, y_img = [], [], [], [], []
    with torch.no_grad():
        for i in ids:
            gt = cv2.imread(str(data / "test" / f"{i}_GT.png"), cv2.IMREAD_GRAYSCALE) > 0
            h, w = gt.shape
            amap, score = model(preprocess(data / "test" / f"{i}.png").to(device))
            amap = F.interpolate(amap.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu()
            s_pix.append(amap.flatten()); y_pix.append(torch.from_numpy(gt).flatten())
            s_img.append(float(score.flatten()[0])); s_max.append(float(amap.max())); y_img.append(bool(gt.any()))
    yi = torch.tensor(y_img)
    return {"pixel AUPRC": auprc(torch.cat(s_pix), torch.cat(y_pix)),
            "image AP": auprc(torch.tensor(s_img), yi), "image AP (largest map value)": auprc(torch.tensor(s_max), yi),
            "test images": len(ids), "defective test images": int(yi.sum())}


def timing(model, device, n: int = 200, warm: int = 30) -> float:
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
    ap.add_argument("--repo", required=True)
    ap.add_argument("--results", required=True, help="the --out folder of train_ssn_ksdd2.py")
    ap.add_argument("--data", required=True, help="the KolektorSDD2 folder (train/, test/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: the first test images")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ssn_shim"))
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from model.supersimplenet import SuperSimpleNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, ids, out = Path(a.data), test_ids(Path(a.data)), {}
    ids = ids[:a.limit] if a.limit else ids
    runs = sorted(p for p in Path(a.results).iterdir() if (p / "weights.pt").exists()) if Path(a.results).exists() else []
    if not runs:
        raise SystemExit(f"no trained runs (weights.pt) under {a.results}")
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        model = SuperSimpleNet(image_size=(H_IN, W_IN), config=cfg)
        res = model.load_state_dict(torch.load(run / "weights.pt", map_location=device), strict=False)
        bad = [k for k in res.missing_keys if not k.startswith("feature_extractor")] + list(res.unexpected_keys)
        if bad:
            raise SystemExit(f"{run}: weights do not match the model: {bad[:5]}")
        model.to(device).eval()
        r = evaluate(model, data, ids, device)
        r["parameters"] = sum(p.numel() for p in model.parameters())
        r["parameters without the backbone"] = sum(p.numel() for n, p in model.named_parameters()
                                                   if not n.startswith("feature_extractor"))
        r["ms per image (batch 1, 640 x 232)"] = timing(model, device)
        r["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        r["epochs"] = cfg["epochs"]
        out[run.name] = r
        print(run.name, json.dumps(r), flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
