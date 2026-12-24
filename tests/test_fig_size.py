"""The accuracy-vs-size figure (scripts/fig_size.py) renders, and its values match the paper's KolektorSDD2 tables."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fig_size as FS  # noqa: E402


def test_values_and_render(tmp_path, monkeypatch):
    assert FS.MODELS["GN-RX"][:4] == (19_168, 1.76, 0.620, 0.815)
    assert FS.MODELS["Božič et al."][3] == 0.675 and FS.MODELS["Božič, size-matched"][3] == 0.397
    assert sum(v[4] for v in FS.MODELS.values()) == 1                     # only SuperSimpleNet is pretrained
    assert all(set(o) == set(FS.MODELS) for o in FS.OFFSETS.values())       # every model labeled in both panels
    out = tmp_path / "f.pdf"
    monkeypatch.setattr(sys, "argv", ["fig_size.py", "--out", str(out)])
    FS.main()
    assert out.stat().st_size > 10_000
