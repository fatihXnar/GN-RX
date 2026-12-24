"""--backbone effb0 (side study, 21 Nov): frozen ImageNet EfficientNet-B0 channels join the learned features of
GN-RX on RGB inputs. Frozen (no gradient, not packed, not trained), counted apart; the fast and reference
computations agree; packed training equals separate training; the untrained model is RX on [x; frozen channels]."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402

pytest.importorskip("torchvision")
BASE = dict(model="gnrx", head_mode="center", trim=0.9, d=4, refine="headg", backbone="effb0", bb_dim=8, bb_stage=3)


def test_frozen_front_end_and_features():
    assert TG.bb_frozen_params("effb0", 3) == 65730 and TG.bb_frozen_params("effb0", 4) == 308660
    x = toy(n=3)[0]
    g = TG.bb_features(x, "effb0", 3, 8)
    assert g.shape == (3, 8, 32, 32) and torch.isfinite(g).all() and not g.requires_grad
    assert torch.allclose(TG.bb_features(x * 7 + 3, "effb0", 3, 8), g, atol=1e-4)   # per-image standardization
    with pytest.raises(ValueError):
        TG.bb_features(torch.randn(1, 4, 16, 16), "effb0", 3, 8)


def test_model_shapes_parameters_and_name():
    torch.manual_seed(0)
    net = TG.build(3, args(**BASE), 0).eval()
    assert net.m.df == 12 + 8 and net.m.head.weight.shape[1] == 20
    assert not any("features.0" in k for k in net.state_dict())          # the backbone is not part of the model
    X = toy(n=4)[0]
    with torch.no_grad():
        y = net(X)
    assert y.shape == (4, 32 * 32) and torch.isfinite(y).all()
    n = TG.result_name(args(**BASE, steps=3000, fraction=0.05))
    assert "bb-effb0" in n
    with pytest.raises(ValueError):
        TG.build(3, args(**dict(BASE, model="head", refine="none", head_mode="linear")), 0)


def test_fast_and_reference_agree():
    torch.manual_seed(0)
    net = TG.build(3, args(**BASE), 0).double().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for q in list(net.m.proj.parameters()) + list(net.m.head.parameters()):
            q.copy_(torch.randn(q.shape, generator=g) * 0.25)
    X = toy(n=3, dtype=torch.float64)[0]
    out = {}
    try:
        for mode in (False, "fused", True):
            TG.FAST[0] = mode
            with torch.no_grad():
                out[mode] = net(X)
    finally:
        TG.FAST[0] = True
    assert float((out["fused"] - out[False]).abs().max()) < 1e-8
    assert float((out[True] - out[False]).abs().max()) < 1e-8


def test_packed_training_equals_separate_training(monkeypatch):
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        X, Y, K = toy(n=12, dtype=torch.float64)
        kw = dict(BASE, steps=5, fraction=0.5)
        n1, _ = TG.train(X, Y, 0.5, 0, args(**kw), "cpu", K)
        nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], args(**kw), "cpu")
        s1, s2 = n1.state_dict(), nets[0].state_dict()
        worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                    if s1[k].is_floating_point())
        assert worst < 1e-6, worst
        assert float(nets[0].m.head.weight.abs().max()) > 0              # the head learns on the joint features
    finally:
        torch.set_default_dtype(torch.float32)
