"""--swa f: the trained model is the uniform mean of the weights after each step of the last share
f of the (packed) training. Also: --flatten acts in the packed training step."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import toy   # noqa: E402
from test_improve import gn   # noqa: E402


def _params(net):
    return {k: p.detach().clone() for k, p in net.named_parameters()}


def test_swa_of_the_last_step_is_the_plain_model_and_longer_differs():
    X, Y, K = toy(n=12)
    torch.manual_seed(0)
    plain, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5), "cpu")
    last, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5, swa=1 / 6), "cpu")
    half, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5, swa=0.5), "cpu")
    p0, p1, p2 = _params(plain[0]), _params(last[0]), _params(half[0])
    assert all(torch.allclose(p0[k], p1[k], atol=1e-6) for k in p0)          # the mean of one iterate: the last
    assert max(float((p2[k] - p0[k]).abs().max()) for k in p0) > 0            # the mean of three differs
    with pytest.raises(SystemExit):
        TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5, swa=0.5, ema=0.9), "cpu")
    assert " swa0.25" in TG.result_name(gn(steps=6, fraction=0.5, swa=0.25))


def test_flatten_acts_in_the_packed_training():
    X, Y, K = toy(n=12, side=64)
    X = X + torch.linspace(0, 3, 64).view(1, 1, 1, 64)
    old = TG.FLATTEN[0]
    try:
        out = {}
        for s in (0.0, 32.0):
            TG.FLATTEN[0] = s
            torch.manual_seed(0)
            nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=4, fraction=0.5, flatten=s), "cpu")
            out[s] = _params(nets[0])
        assert max(float((out[0.0][k] - out[32.0][k]).abs().max()) for k in out[0.0]) > 0
    finally:
        TG.FLATTEN[0] = old
