"""Result figures of the paper: fig_labels.py (with and without the KolektorSDD panel) and fig_maps.py render."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fig_labels as FL  # noqa: E402
import fig_maps as FM  # noqa: E402


def test_labels(tmp_path, monkeypatch):
    assert FL.SYN["GN-RX"][1] == 0.849 and FL.KSDD2["GN-RX"][-1] == 0.815
    k = tmp_path / "k.json"
    k.write_text(json.dumps({"N": [0, 5, 33], "models": {"GN-RX": [0.5, 0.7, 0.8], "PW S": [None, 0.6, 0.66]}}))
    for extra in ([], ["--ksdd", str(k)]):
        out = tmp_path / f"l{len(extra)}.pdf"
        monkeypatch.setattr(sys, "argv", ["fig_labels.py", "--out", str(out), *extra])
        FL.main()
        assert out.stat().st_size > 5_000


def test_maps_and_crop(tmp_path, monkeypatch):
    v = np.zeros((40, 20), bool); v[2:38, 1:19] = True
    m = np.zeros((40, 20), bool); m[30:34, 10:12] = True
    FM.CROP = 18
    rs, cs = FM.crop_box(v, m)
    assert rs.stop - rs.start == 18 and cs.stop - cs.start == 18 and v[rs, cs].all() and m[rs, cs].sum() == m.sum()
    z, syn = {}, []
    for kind in ("foreign", "size"):
        z[f"syn_{kind}__image"] = np.random.rand(3, 16, 16).astype(np.float32)
        z[f"syn_{kind}__mask"] = np.random.rand(16, 16) > 0.9
        for name in FM.SYN_COLS:
            z[f"syn_{kind}__{name}"] = np.random.randn(16, 16).astype(np.float16)
        syn.append({"kind": kind})
    z["ksdd2_3__image"] = (np.random.rand(3, 40, 20) * 255).astype(np.uint8)
    z["ksdd2_3__valid"], z["ksdd2_3__mask"] = v, m
    for name in FM.KSDD2_COLS:
        z[f"ksdd2_3__{name}"] = np.random.randn(40, 20).astype(np.float16)
    np.savez(tmp_path / "maps.npz", **z)
    (tmp_path / "maps.json").write_text(json.dumps({"synthetic": syn, "ksdd2": [{"test index": 3}]}))
    out = tmp_path / "m.pdf"
    monkeypatch.setattr(sys, "argv", ["fig_maps.py", "--maps", str(tmp_path / "maps"), "--out", str(out)])
    FM.main()
    assert out.stat().st_size > 5_000
