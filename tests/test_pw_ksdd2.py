"""pw_ksdd2.py (24 Nov): PW tiny and PW S on KolektorSDD2-shaped data with the official splits. Balanced batches from
the masked defective images, padding without gradient, N = 0 refused, and an end-to-end run that writes the results."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import pw_ksdd2 as PK              # noqa: E402
from test_ksdd2_zero import fake_set   # noqa: E402


def write(ks: Path, masked_every: int = 6):
    for split, n, sd in (("train", 12, 0), ("test", 6, 1)):
        d = fake_set(ks, n, sd)
        d["X"] = (d["X"].float() * 255).round().to(torch.uint8)            # as make_ksdd2_sets.py stores them
        d["train_mean"], d["train_std"] = torch.tensor([120.0, 120.0, 120.0, 0.0]), torch.tensor([60.0, 60.0, 60.0, 1.0])
        if split == "train":
            idx = torch.arange(n)
            d["seg"] = {0: torch.zeros(n, dtype=torch.bool), 16: idx % masked_every == 0, 246: idx % 3 == 0}
        torch.save(d, ks / "KSDD2" / f"{split}.pt")


def test_batches_and_loading(tmp_path):
    ks = tmp_path / "ks"
    write(ks)
    X, V, Y, seg = PK.load(ks, "train")
    assert X.shape == (12, 3, 48, 128) and V.shape == (12, 48, 128) and bool(V[:, :, 8:120].all()) and not bool(V[:, :, :8].any())
    assert abs(float(X[:, :, V[0]].mean())) < 3                          # standardized
    rows = PK.batches(Y, seg[16], 50, 8, 0)
    defect = Y.flatten(1).bool().any(1)
    assert rows.shape == (50, 8)
    assert set(rows[:, :4].flatten().tolist()) <= set((defect & seg[16]).nonzero()[:, 0].tolist())
    assert not bool(defect[rows[:, 4:]].any())
    with pytest.raises(SystemExit):
        PK.batches(Y, seg[0], 5, 8, 0)


def test_end_to_end(tmp_path):
    ks = tmp_path / "ks"
    write(ks)
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "scripts/pw_ksdd2.py"), "--sets", str(ks), "--out", str(out), "--splits", "16",
           "246", "--seeds", "0", "--steps", "6", "--device", "cpu"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    for n in (16, 246):
        R = json.loads((out / f"seg{n}" / "KSDD2" / "results_s0.json").read_text(encoding="utf-8"))
        assert set(R) == {f"Baseline: PW tiny N={n}", f"Baseline: PW S N={n}"}
        for v in R.values():
            assert 0 <= v["AUPRC"] <= 1 and 0 <= v["image AP (top256)"] <= 1 and v["steps"] == 6
        assert R[f"Baseline: PW tiny N={n}"]["parameters"] == 20557 and R[f"Baseline: PW S N={n}"]["parameters"] == 76369
    assert json.loads((out / "seg16" / "KSDD2" / "results_s0.json").read_text(encoding="utf-8"))["Baseline: PW S N=16"]["masked defective images"] == 2
    rl = subprocess.run(cmd[:-6] + ["--splits", "246", "--seeds", "0", "--steps", "2", "--device", "cpu", "--models", "PW L",
                                    "U-Net L"], capture_output=True, text=True, cwd=ROOT)
    assert rl.returncode == 0, rl.stderr[-2000:]
    R = json.loads((out / "seg246" / "KSDD2" / "results_s0.json").read_text(encoding="utf-8"))
    assert R["Baseline: PW L N=246"]["parameters"] == 904069 and R["Baseline: U-Net L N=246"]["parameters"] == 912627
    r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)          # finished entries are skipped
    assert r2.returncode == 0 and "pixel AUPRC" not in r2.stdout
    r0 = subprocess.run(cmd[:-6] + ["--splits", "0", "--seeds", "0", "--steps", "6", "--device", "cpu"],
                        capture_output=True, text=True, cwd=ROOT)
    assert r0.returncode != 0


def test_time_baselines_smoke(tmp_path):
    """time_baselines.py (24 Nov) runs every case on the CPU and writes its table."""
    out = tmp_path / "tb"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/time_baselines.py"), "--devices", "cpu", "--n", "1", "1",
                        "--warm", "0", "0", "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["results"]
    assert len(R) == 9 and all(x["GFLOP"] > 0 and x["ms per image"] > 0 for x in R)
    g = {(x["input"], x["model"]): x for x in R}
    assert g[("KolektorSDD2", "GN-RX")]["parameters"] == 19168 and abs(g[("KolektorSDD2", "GN-RX")]["GFLOP"] - 1.75) < 0.01
    assert abs(g[("KolektorSDD2", "EfficientAD-S, tiles")]["GFLOP"] - 3 * g[("256 x 256", "EfficientAD-S")]["GFLOP"]) < 1
