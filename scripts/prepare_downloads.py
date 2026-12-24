"""Everything the experiments fetch from the internet, before the first training (23 Dec 2026): the Describable Textures
Dataset (DTD), the ImageNet weights of ResNet-18 and Wide-ResNet-50-2 (torchvision), and the EfficientAD-S teacher. A
run of several days then needs no network after its first minutes. What is there is checked and kept.

  python scripts/prepare_downloads.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

DTD_IMAGES = 5640


def dtd(root: Path) -> None:
    from torchvision.datasets import DTD
    base = root / "dtd"
    n = len(list((base / "dtd/images").rglob("*.jpg")))
    if n != DTD_IMAGES:
        if base.exists():                                 # torchvision takes any existing folder as complete
            aside = root / f"dtd_incomplete_{int(time.time())}"
            os.replace(base, aside)
            print(f"DTD: {n} of {DTD_IMAGES} images; renamed to {aside.name}, downloading again", flush=True)
            for c in root.glob("dtd_cv2_*.pt"):           # textures cached from the incomplete folder
                os.replace(c, c.with_name(c.name + ".broken"))
        DTD(str(root), split="train", download=True)
        n = len(list((base / "dtd/images").rglob("*.jpg")))
        if n != DTD_IMAGES:
            raise RuntimeError(f"DTD: {n} images instead of {DTD_IMAGES}")
    print(f"DTD: {n} images", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dtd", type=Path, default=Path("../Data/External/DTD"))
    ap.add_argument("--weights-dir", type=Path, default=Path("../Data/External/efficientad"))
    ap.add_argument("--pause", type=float, default=30, help="seconds before the second attempt; then twice, three times")
    a = ap.parse_args()
    a.dtd.mkdir(parents=True, exist_ok=True)

    def weights():
        from torchvision import models as M
        M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
        M.wide_resnet50_2(weights=M.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        print("ResNet-18 and Wide-ResNet-50-2: ready", flush=True)

    def teacher():
        import efficientad
        efficientad.teacher(a.weights_dir, True)
        print("EfficientAD-S teacher: ready", flush=True)

    failed = []
    for name, get in (("DTD", lambda: dtd(a.dtd)), ("ImageNet weights", weights), ("EfficientAD-S teacher", teacher)):
        for attempt in range(1, 5):                       # a short network failure must not cost these experiments
            try:
                get()
                break
            except (OSError, RuntimeError) as e:          # URLError is an OSError; a wrong checksum a RuntimeError
                print(f"{name}, attempt {attempt}: {e}", flush=True)
                if attempt < 4:
                    time.sleep(a.pause * attempt)
        else:
            failed.append(name)
    if failed:
        raise SystemExit(f"download error: {', '.join(failed)}")


if __name__ == "__main__":
    main()
