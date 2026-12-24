"""scripts/train_packed.py: crops of 256 pixels or more are trained one model per pass (no packing)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_packed as T  # noqa: E402


def test_crop_side_and_rule(tmp_path):
    for side in (64, 256):
        d = tmp_path / f"s{side}"
        d.mkdir()
        torch.save({"X": torch.zeros(2, 3, side, side, dtype=torch.uint8)}, d / "train.pt")
        assert T.crop_side(d) == side
    assert T.crop_side(tmp_path / "s64") < T.PACK_MAX_SIDE <= T.crop_side(tmp_path / "s256")
