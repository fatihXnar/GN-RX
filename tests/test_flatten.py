"""--flatten sigma (off by default): the input minus its large-scale shading,
in training and at inference. 0 (default) is the frozen model."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402


@pytest.fixture
def fl():
    old = TG.FLATTEN[0]
    yield TG.FLATTEN
    TG.FLATTEN[0] = old


def test_lowpass_removes_constant_and_shading_keeps_small_detail(fl):
    H, W = 128, 192
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    x = torch.zeros(2, 3, H, W)
    x[0] += 5.0                                              # a constant image
    x[1] += 0.02 * xx                                        # a brightness ramp of 3.8 over the width
    x[1, :, 60:64, 90:94] += 2.0                             # a small bright defect
    y = TG.flatten_lowpass(x, 64.0)
    assert float(y[0].abs().max()) < 1e-4                    # the constant is gone
    inner = y[1, :, 32:-32, 48:-48].clone()
    inner[:, 28:32, 42:46] = 0                               # (the defect, at 60-64 x 90-94)
    assert float(inner.abs().max()) < 0.25                   # >= 93% of the ramp (3.8) gone away from the borders
    assert float(y[1, :, 60:64, 90:94].mean()) > 1.8         # the defect stays
    assert torch.equal(TG.flatten_lowpass(x, 0.0), x)
    fl[0] = 0.0
    assert torch.equal(TG.flatten_lowpass(x), x)             # off by default


def test_build_and_name(fl):
    a = TG.build_parser(sets_required=False).parse_args(TG.expand_presets(["--final", "--flatten", "64"]))
    TG.build(3, a, 0)
    assert TG.FLATTEN[0] == 64.0
    assert " fl64" in TG.result_name(a) if hasattr(TG, "result_name") else True
    a0 = TG.build_parser(sets_required=False).parse_args(TG.expand_presets(["--final"]))
    TG.build(3, a0, 0)
    assert TG.FLATTEN[0] == 0.0


def test_training_and_inference_use_it(fl):
    X, Y, K = toy(n=16, side=64)
    X = X + torch.linspace(0, 3, 64).view(1, 1, 1, 64)       # shading
    nets = {}
    for s in (0.0, 32.0):
        fl[0] = s
        torch.manual_seed(0)
        nets[s], _ = TG.train(X, Y, 1.0, 0, args(model="gnrx", steps=4, flatten=s), "cpu", K)
    fl[0] = 32.0
    with torch.no_grad():
        a = nets[32.0](X[:4])
        fl[0] = 0.0
        b = nets[32.0](X[:4])
    assert not torch.allclose(a, b)                          # forward reads the option
    w0 = torch.cat([p.flatten() for p in nets[0.0].parameters()])
    w1 = torch.cat([p.flatten() for p in nets[32.0].parameters()])
    assert not torch.allclose(w0, w1)                        # training saw other inputs
