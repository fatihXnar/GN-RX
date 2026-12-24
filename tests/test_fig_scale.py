"""The image-size and cost figure (scripts/fig_scale.py), which replaced three small tables of the paper (25 Nov)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import fig_scale as FS  # noqa: E402


def test_data_and_render(tmp_path):
    n = len(FS.SIDES)
    for d in (FS.TEST_SIZE, FS.TRAIN_SIZE, FS.TIME_MS):
        assert all(len(v) == n for v in d.values())
    assert len(FS.TRAIN_COST) == n and all(", " in t for t in FS.TRAIN_COST)
    assert max(FS.TRAIN_SIZE["5% labels"]) == FS.TRAIN_SIZE["5% labels"][1]          # 128 px best with 5% labels
    assert all(a < b for a, b in zip(FS.TIME_MS["RTX 5090"], FS.TIME_MS["RTX 5090"][1:]))
    out = tmp_path / "s.pdf"
    FS.figure(str(out), str(tmp_path / "s.png"))
    assert out.stat().st_size > 5000 and (tmp_path / "s.png").exists()
