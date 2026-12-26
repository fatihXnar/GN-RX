"""The trained models of Bozic, Tabernik and Skocaj (mixed-segdec-net-comind2021) on KolektorSDD, with the metrics of this
project (24 Nov 2026, the second real data set), as eval_bozic_ksdd2.py does for KolektorSDD2.

Their code trains one model per fold (--FOLD 0, 1, 2) and resizes every gray image to 512 x 1408; the segmentation map
is 1/8 of that. Here, for each run and fold, the model scores the test items of the fold (split_33_33.pyb):
  pixel AUPRC   their segmentation logits upsampled bilinearly to each original image, against the original masks
  image AP      from their classification output, and for reference from the largest pixel score
per fold, and pooled over the three folds (every image is a test image once). Results: <out> (JSON).

Usage (from their repository folder, whose models.py is imported):
  python <code>/scripts/eval_bozic_ksdd.py --repo . --results ../RESULTS/KSDD --data <KolektorSDD> \
      --splits splits/KSDD --runs N_0_r1 N_5_r1 ... --out ../bozic_ksdd_eval.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnrx.evaluate import auprc  # noqa: E402

W_IN, H_IN = 512, 1408


def test_images(data: Path, splits: Path, fold: int) -> list[Path]:
    _, te = pickle.load(open(splits / "split_33_33.pyb", "rb"))
    out = []
    for item, _ in sorted(te[fold]):
        out += sorted(p for p in (data / item).glob("Part*.jpg") if f"{item}_{p.stem}" != "kos21_Part7")
    return out


def score(model, images: list[Path], device):
    s_pix, y_pix, s_img, s_max, y_img = [], [], [], [], []
    with torch.no_grad():
        for p in images:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(str(p.with_name(p.stem + "_label.bmp")), cv2.IMREAD_GRAYSCALE) > 0
            h, w = gt.shape
            x = cv2.resize(img, dsize=(W_IN, H_IN)).astype(np.float32) / 255.0
            x = torch.from_numpy(x)[None, None].to(device)
            pred, seg = model(x)
            seg = F.interpolate(seg.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu()
            s_pix.append(seg.flatten()); y_pix.append(torch.from_numpy(gt).flatten())
            s_img.append(float(pred.flatten()[0])); s_max.append(float(seg.max())); y_img.append(bool(gt.any()))
    return torch.cat(s_pix), torch.cat(y_pix), torch.tensor(s_img), torch.tensor(s_max), torch.tensor(y_img)


def metrics(sp, yp, si, sm, yi) -> dict:
    return {"pixel AUPRC": auprc(sp, yp), "image AP": auprc(si, yi), "image AP (largest pixel score)": auprc(sm, yi),
            "test images": int(len(yi)), "defective test images": int(yi.sum())}


def model_path(results: Path, run: str, fold: int) -> Path | None:
    for p in (results / run / f"FOLD_{fold}" / "models" / "final_state_dict.pth",
              results / run / "models" / f"FOLD_{fold}" / "final_state_dict.pth"):
        if p.exists():
            return p
    hits = sorted((results / run).glob(f"**/FOLD_{fold}/**/final_state_dict.pth"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--results", required=True, help="their RESULTS_PATH/KSDD")
    ap.add_argument("--data", required=True, help="the KolektorSDD folder (kos01 ... kos50)")
    ap.add_argument("--splits", required=True, help="their splits/KSDD folder")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-all", action="store_true", help="exit with an error if a run has no model (reproduce.py)")
    a = ap.parse_args()
    missing = []
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from models import SegDecNet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for run in a.runs:
        if run in out and "pooled" in out[run]:
            continue
        parts, r = [], {}
        for fold in (0, 1, 2):
            path = model_path(Path(a.results), run, fold)
            if path is None:
                print(f"{run} fold {fold}: no model", flush=True)
                missing.append(f"{run}")
                break
            model = SegDecNet(device, W_IN, H_IN, 1)
            model.load_state_dict(torch.load(path, map_location=device))
            model.to(device).eval()
            model.set_gradient_multipliers(0)            # set by their training loop; forward needs it (no effect)
            res = score(model, test_images(Path(a.data), Path(a.splits), fold), device)
            r[f"fold {fold}"] = metrics(*res)
            parts.append(res)
        if len(parts) < 3:
            continue
        r["pooled"] = metrics(*[torch.cat([p[i] for p in parts]) for i in range(5)])
        r["mean over folds"] = {k: float(np.mean([r[f"fold {f}"][k] for f in range(3)]))
                                for k in ("pixel AUPRC", "image AP", "image AP (largest pixel score)")}
        r["parameters"] = sum(p.numel() for p in model.parameters())
        out[run] = r
        print(run, json.dumps(r["mean over folds"]), json.dumps(r["pooled"]), flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))

    if missing and a.require_all:
        raise SystemExit(f"{len(missing)} runs without a model: {missing}")

if __name__ == "__main__":
    main()
