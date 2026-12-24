"""efficientad.py (22 Nov): shapes of the reference networks (56 x 56 maps from 256 px), the teacher state-dict layout
of the published weights (Sequential indices 0, 3, 6, 8), and an end-to-end smoke run on MVTec-shaped and
KolektorSDD2-shaped data (random teacher, 20 steps)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import efficientad as E   # noqa: E402
from test_ksdd2_zero import fake_set   # noqa: E402


def test_shapes_and_teacher_layout():
    x = torch.zeros(1, 3, 256, 256)
    assert E.pdn_small(384)(x).shape == (1, 384, 56, 56) and E.pdn_small(768)(x).shape == (1, 768, 56, 56)
    assert E.autoencoder()(x).shape == (1, 384, 56, 56)
    keys = {k.split(".")[0] for k in E.pdn_small(384).state_dict()}
    assert keys == {"0", "3", "6", "8"}
    p = sum(q.numel() for q in E.pdn_small(384).parameters())
    assert 2.6e6 < p < 2.8e6                                       # PDN-S, as in the paper (about 2.7M)


def test_smoke_runs(tmp_path):
    g = torch.Generator().manual_seed(0)
    mv = tmp_path / "mv"
    (mv / "carpet").mkdir(parents=True)
    for split, n in (("train", 12), ("test", 6)):
        X = torch.rand(n, 3, 64, 64, generator=g)
        Y = torch.zeros(n, 64, 64, dtype=torch.uint8)
        if split == "test":
            Y[::2, 10:20, 10:20] = 1
        torch.save({"X": X.half(), "Y": Y, "K": torch.zeros_like(Y)}, mv / "carpet" / f"{split}.pt")
    ks = tmp_path / "ks"
    (ks / "KSDD2").mkdir(parents=True)
    for split, n, sd in (("train", 12, 0), ("test", 6, 1)):
        torch.save(fake_set(ks, n, sd), ks / "KSDD2" / f"{split}.pt")
    for data, sets, cat in (("mvtec", mv, "carpet"), ("ksdd2", ks, "KSDD2")):
        out = tmp_path / f"out_{data}"
        r = subprocess.run([sys.executable, str(ROOT / "scripts/efficientad.py"), "--data", data, "--sets", str(sets),
                            "--out", str(out), "--categories", "carpet", "--seeds", "0", "--smoke", "--device", "cpu"],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        R = json.loads((out / cat / "results_s0.json").read_text(encoding="utf-8"))["Baseline: EfficientAD-S 0%"]
        assert 0 <= R["AUPRC"] <= 1 and R["steps"] == 20


def test_channel_stats_match_full_tensor():
    """The running-sum teacher statistics equal the mean and std of all outputs at once."""
    import efficientad as EA
    torch.manual_seed(0)
    t = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3), torch.nn.ReLU(), torch.nn.Conv2d(5, 4, 3))
    X = torch.rand(11, 3, 40, 40)
    with torch.no_grad():
        m, s = EA.channel_stats(t, X, "cpu", batch=4)
        outs = torch.cat([t(EA.prep(X[i:i + 4])) for i in range(0, len(X), 4)])
    assert torch.allclose(m, outs.mean((0, 2, 3), keepdim=True), atol=1e-5)
    assert torch.allclose(s, outs.std((0, 2, 3), keepdim=True), atol=1e-5)


def test_tiles_cover_and_stitch_back():
    """--tiles (23 Nov): square tiles along the longer side cover the image, and stitching the tiles of an image
    gives the image back (the overlaps are means of equal values)."""
    assert E.tile_offsets(248, 672) == [0, 212, 424] and E.tile_offsets(64, 64) == [0]
    g = torch.Generator().manual_seed(0)
    for h, w in ((24, 70), (70, 24), (32, 32), (20, 41)):
        x = torch.rand(3, 2, h, w, generator=g)
        offs = E.tile_offsets(h, w)
        s = min(h, w)
        assert offs[0] == 0 and offs[-1] == max(h, w) - s and all(b - a <= s for a, b in zip(offs, offs[1:]))
        T = E.tiles_of(x)
        assert T.shape == (len(offs) * 3, 2, s, s)
        back = torch.stack([E.stitch(T[:, c], h, w) for c in range(2)], 1)
        assert torch.allclose(back, x, atol=1e-6)


def test_smoke_run_with_tiles(tmp_path):
    ks = tmp_path / "ks"
    (ks / "KSDD2").mkdir(parents=True)
    for split, n, sd in (("train", 12, 0), ("test", 6, 1)):
        torch.save(fake_set(ks, n, sd), ks / "KSDD2" / f"{split}.pt")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/efficientad.py"), "--data", "ksdd2", "--sets", str(ks),
                        "--out", str(out), "--seeds", "0", "--smoke", "--device", "cpu", "--tiles"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads((out / "KSDD2" / "results_s0.json").read_text(encoding="utf-8"))
    assert list(R) == ["Baseline: EfficientAD-S tiles 0%"]
    assert 0 <= R["Baseline: EfficientAD-S tiles 0%"]["AUPRC"] <= 1 and R["Baseline: EfficientAD-S tiles 0%"]["input"] == "square tiles"
