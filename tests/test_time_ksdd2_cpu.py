"""time_ksdd2_cpu.py (9 Dec 2026: --device cuda added for the 8 GB laptop): the CPU path with stand-in repositories of
Bozic et al. and SuperSimpleNet (the real ones are not in the test environment); the GPU path needs a GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import time_ksdd2_cpu as TC  # noqa: E402


def _repos(tmp_path):
    bz = tmp_path / "bozic"; bz.mkdir()
    (bz / "models.py").write_text(
        "import torch\n"
        "class SegDecNet(torch.nn.Module):\n"
        "    def __init__(self, device, w, h, c):\n"
        "        super().__init__(); self.c = torch.nn.Conv2d(c, 2, 3, padding=1).to(device)\n"
        "    def set_gradient_multipliers(self, m): pass\n"
        "    def forward(self, x): return self.c(x)\n")
    ss = tmp_path / "ssn"; (ss / "model").mkdir(parents=True)
    (ss / "model" / "__init__.py").write_text("")
    (ss / "model" / "supersimplenet.py").write_text(
        "import torch\n"
        "class SuperSimpleNet(torch.nn.Module):\n"
        "    def __init__(self, image_size, config):\n"
        "        super().__init__(); self.c = torch.nn.Conv2d(3, 1, 3, padding=1)\n"
        "    def forward(self, x): return self.c(x)\n")
    return bz, ss


def test_cpu_path_writes_both_thread_counts(tmp_path, monkeypatch):
    bz, ss = _repos(tmp_path)
    out = tmp_path / "t"
    monkeypatch.setattr(sys, "argv", ["time_ksdd2_cpu.py", "--frozen", "--mixed --refine head0", "--bozic-repo", str(bz),
                                      "--ssn-repo", str(ss), "--threads", "1", "--n", "1", "--warm", "1", "--out", str(out)])
    TC.main()
    r = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert r["device"] == "cpu" and set(r["models"]) == {"GN-RX", "Bozic et al.", "SuperSimpleNet"}
    assert all("ms per image, 1 threads" in m for m in r["models"].values())
    assert out.with_suffix(".md").read_text(encoding="utf-8").startswith("# CPU time per KolektorSDD2 image")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_path(tmp_path, monkeypatch):
    bz, ss = _repos(tmp_path)
    out = tmp_path / "g"
    monkeypatch.setattr(sys, "argv", ["time_ksdd2_cpu.py", "--frozen", "--mixed --refine head0", "--bozic-repo", str(bz),
                                      "--ssn-repo", str(ss), "--device", "cuda", "--n", "2", "--warm", "1", "--out", str(out)])
    TC.main()
    r = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert all("ms per image, GPU" in m for m in r["models"].values())
