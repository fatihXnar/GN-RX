"""ksdd2_zero.py (22 Nov): PaDiM and PatchCore on KolektorSDD2-shaped data (RGB + valid channel, long images, network
input keeping the aspect ratio), random backbone weights; the metrics leave the padding out."""
from __future__ import annotations

import subprocess
import sys
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
pytest.importorskip("torchvision")
import ksdd2_zero as KZ   # noqa: E402


def fake_set(folder: Path, n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 4, 48, 128, generator=g)
    X[:, 3] = 0; X[:, 3, :, 8:120] = 1
    Y = torch.zeros(n, 48, 128, dtype=torch.uint8)
    Y[::3, 10:20, 30:50] = 1
    X[::3, :3, 10:20, 30:50] += 0.5
    X[:, :3] = X[:, :3].clamp(0, 1)
    (folder / "KSDD2").mkdir(parents=True, exist_ok=True)
    return {"X": X.half(), "Y": Y, "K": torch.zeros_like(Y)}


def test_metrics_ignore_padding():
    s = torch.zeros(2, 4, 6); Y = torch.zeros(2, 4, 6, dtype=torch.uint8); V = torch.ones(2, 4, 6, dtype=torch.bool)
    Y[0, 1, 1] = 1; s[0, 1, 1] = 5.0
    V[:, :, 5] = False; s[1, :, 5] = 100.0                     # a huge score in the padding must not count
    m = KZ.metrics(s, Y, V)
    assert m["AUPRC"] == pytest.approx(1.0) and m["image AP (max)"] == pytest.approx(1.0)


def test_runs_end_to_end(tmp_path):
    for split, n, sd in (("train", 12, 0), ("test", 6, 1)):
        torch.save(fake_set(tmp_path, n, sd), tmp_path / "KSDD2" / f"{split}.pt")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/ksdd2_zero.py"), "--sets", str(tmp_path), "--out", str(out),
                        "--seeds", "0", "--smoke", "--device", "cpu", "--net-size", "64", "160", "--coreset-max", "64"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads((out / "KSDD2" / "results_s0.json").read_text(encoding="utf-8"))
    for k in ("Baseline: PaDiM 0%", "Baseline: PaDiM shared 0%", "Baseline: PatchCore 0%"):
        assert 0 <= R[k]["AUPRC"] <= 1 and 0 <= R[k]["image AP (max)"] <= 1


def test_load_uint8_sets(tmp_path):
    """make_ksdd2_sets.py stores X as uint8 (RGB 0-255, valid channel 0/1): load scales RGB to [0, 1] (22 Nov: the
    first runs stopped with 'expected raw values in [0, 1]')."""
    d = fake_set(tmp_path, 4, 0)
    X8 = (d["X"].float() * 255).round().to(torch.uint8)
    X8[:, 3] = (d["X"][:, 3] > 0.5).to(torch.uint8)
    torch.save({"X": X8, "Y": d["Y"], "K": d["K"]}, tmp_path / "KSDD2" / "train.pt")
    rgb, V, Y = KZ.load(tmp_path, "train")
    assert rgb.dtype == torch.float32 and float(rgb.max()) <= 1.0 and float(rgb.max()) > 0.9
    assert torch.equal(V, d["X"][:, 3] > 0.5)
    assert torch.allclose(rgb, X8[:, :3].float() / 255)
