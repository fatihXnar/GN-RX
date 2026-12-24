"""--head-bound kappa (21 Nov): the head term and the refinement residual become kappa tanh(./kappa), so the learned
corrections can never replace the RX score. 0 (default) is the frozen model; the untrained model is unchanged;
the fast, block and reference computations agree, and packed training equals separate training."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402
from test_gnrx_screen import hard_images, trained_like   # noqa: E402

BASE = dict(model="gnrx", head_mode="center", trim=0.9, d=4, refine="headg")


@pytest.fixture
def kappa():
    old = TG.HEAD_BOUND[0]
    yield TG.HEAD_BOUND
    TG.HEAD_BOUND[0] = old


def test_bound_function(kappa):
    h = torch.linspace(-700, 700, 101, dtype=torch.float64)
    kappa[0] = 0.0
    assert torch.equal(TG.bound(h), h) and TG.bound(0.0) == 0.0
    kappa[0] = 2.0
    b = TG.bound(h)
    assert float(b.abs().max()) <= 2.0 and torch.all(b[1:] >= b[:-1])
    small = torch.tensor([1e-4, -1e-4], dtype=torch.float64)
    assert float((TG.bound(small) - small).abs().max()) < 1e-11       # identity near 0
    assert TG.bound(0.0) == 0.0                                       # no head (nohead): nothing to bound


def test_build_sets_the_bound_and_the_name(kappa):
    TG.build(3, args(**BASE, head_bound=3.0), 0)
    assert kappa[0] == 3.0
    TG.build(3, args(**BASE), 0)                                      # absent: unbounded (old commands, --frozen)
    assert kappa[0] == 0.0
    a = args(**BASE, head_bound=2.0, steps=3000, fraction=0.05)
    assert " hb2" in TG.result_name(a)


def test_bounded_head_limits_the_correction(kappa):
    """With a large head the bounded logit stays within kappa of the logit without the head (same RX statistics are
    not guaranteed through the EM weights, so compare with the head's own share: |logit - RX part| <= kappa)."""
    net = trained_like(head_mode="center", trim=0.9, d=4)
    with torch.no_grad():
        net.m.head.weight.mul_(400.0)
        x = hard_images()
        kappa[0] = 0.0
        free = net(x)
        kappa[0] = 2.0
        bounded = net(x)
    assert float(free.abs().max()) > 50                               # unbounded: the head dominates
    assert float(bounded.abs().max()) < float(free.abs().max()) / 5


@pytest.mark.parametrize("kw", [dict(head_mode="center", trim=0.9, d=4), dict(), dict(head_mode="addc", trim=0.9, d=4),
                                dict(head_mode="white", trim=0.9, d=4), dict(model="nohead", rx="robust")])
def test_fast_block_and_reference_agree_with_the_bound(kappa, monkeypatch, kw):
    kappa[0] = 2.5
    try:
        net, x = trained_like(**dict(kw)), hard_images()
        out = {}
        for mode in (False, "fused"):
            TG.FAST[0] = mode
            with torch.no_grad():
                out[mode] = net(x)
        assert float((out["fused"] - out[False]).abs().max()) < 1e-9, kw
        TG.FAST[0] = True
        for block in (1 << 20, 15 * 1024):
            monkeypatch.setattr(TG, "BLOCK", block)
            with torch.no_grad():
                assert float((net(x) - out[False]).abs().max()) < 1e-9, (kw, block)
    finally:
        TG.FAST[0] = True


def test_untrained_model_is_unchanged(kappa):
    X = toy(n=4)[0]
    torch.manual_seed(0)
    net = TG.build(3, args(**BASE), 0).eval()
    with torch.no_grad():
        kappa[0] = 0.0
        y0 = net(X)
        kappa[0] = 2.0
        y1 = net(X)
    assert float((y0 - y1).abs().max()) < 1e-5                        # head ~ 0 and residual 0 at the start


def test_packed_training_equals_separate_training_with_the_bound(monkeypatch, kappa):
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        X, Y, K = toy(n=12, dtype=torch.float64)
        for extra in (dict(), dict(pyramid=2, dilate=True)):
            kw = dict(BASE, steps=6, fraction=0.5, head_bound=2.0, **extra)
            n1, _ = TG.train(X, Y, 0.5, 0, args(**kw), "cpu", K)
            nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], args(**kw), "cpu")
            s1, s2 = n1.state_dict(), nets[0].state_dict()
            worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                        if s1[k].is_floating_point())
            assert worst < 1e-6, (extra, worst)
            assert kappa[0] == 2.0
    finally:
        torch.set_default_dtype(torch.float32)
