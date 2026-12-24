"""Architecture options (2026-11-16): the EM step over all positions (--em-all), the input pyramid
with shared weights (--pyramid) and dilation in the last level (--dilate), the contrast-gated refinement head
(--refine headg) and the learned image score (--img-head). All are off by default and keep the start of the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402

BASE = dict(model="gnrx", head_mode="center", trim=0.9, d=4, refine="head0")


def gn(**kw):
    return args(**{**BASE, **kw})


def net_of(seed=0, c=3, **kw):
    torch.manual_seed(seed)
    return TG.build(c, gn(**kw), seed).eval()


def randomize(net, seed=1, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return net


def test_em_all_agrees_across_the_three_rx_implementations():
    torch.manual_seed(0)
    x, f = torch.randn(2, 3, 12, 16, dtype=torch.float64), torch.randn(2, 4, 12, 16, dtype=torch.float64)
    a, t = torch.tensor(1.3, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
    hw, hb = torch.randn(4, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)
    for em_all in (False, True):
        r1 = TG.fast_logit(x, f, a, t, hw, hb, "em", 0.8, 1, TG.RIDGE, True, em_all=em_all)
        r2 = TG.block_logit(x, f, a, t, hw, hb, "em", 0.8, 1, TG.RIDGE, True, em_all=em_all)
        assert torch.allclose(r1, r2, atol=1e-9)
    base = TG.fast_logit(x, f, a, t, hw, hb, "em", 0.8, 1, TG.RIDGE, True)
    assert not torch.allclose(base, r1)                   # all positions weighted: another background
    v = torch.ones(2, 12 * 16, dtype=torch.bool)
    assert torch.allclose(TG.fast_logit(x, f, a, t, hw, hb, "em", 0.8, 1, TG.RIDGE, True, valid=v, em_all=True), r1,
                          atol=1e-9)
    # the reference path of the network (no fused computation) gives the same scores
    net = randomize(net_of(em_all=True, refine="none")).double()
    X = torch.randn(2, 3, 12, 16, dtype=torch.float64)
    with torch.no_grad():
        fast = net(X)
        old = TG.FAST[0]
        TG.FAST[0] = False
        try:
            ref = net(X)
        finally:
            TG.FAST[0] = old
    assert torch.allclose(fast, ref, atol=1e-8)


def test_options_keep_the_start_and_the_parameters():
    X = toy(n=3)[0]
    with torch.no_grad():
        base = net_of()(X)
        for kw in (dict(pyramid=3), dict(dilate=True), dict(refine="headg"), dict(pyramid=2, dilate=True)):
            assert torch.allclose(net_of(**kw)(X), base, atol=1e-5), kw     # f = 0, refinements start at zero
    n0 = net_of().n_parameters()
    assert net_of(pyramid=3, dilate=True).n_parameters() == n0           # no extra parameters
    assert net_of(refine="headg").n_parameters() == n0 + 5               # head0 504 + the 5 biases of head
    assert net_of(img_head=True).n_parameters() == n0 + 28


def test_pyramid_sums_the_scales_with_shared_weights():
    net = randomize(net_of(pyramid=3))
    m = net.m
    x = torch.randn(2, 3, 32, 40)
    with torch.no_grad():
        want = m._features(x)
        for k in (1, 2):
            xs = F.avg_pool2d(x, 2 ** k, ceil_mode=True)
            want = want + F.interpolate(m._features(xs), size=(32, 40), mode="bilinear", align_corners=False)
        assert torch.allclose(m.features(x), want, atol=1e-6)
        m.pyramid = 1
        assert torch.allclose(m.features(x), m._features(x))


def test_gated_head_leaves_flat_images_alone():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16)
    assert torch.allclose(TG.contrast_gate(torch.full((1, 3, 8, 8), 0.3)), torch.zeros(1))
    near = 0.3 + 1e-6 * torch.randn(1, 3, 8, 8)
    assert float(TG.contrast_gate(near)) < 1e-5 and float(TG.contrast_gate(x).min()) > 0.999
    v = torch.zeros(2, 256, dtype=torch.bool); v[:, :128] = True
    xp = x.clone(); xp[:, :, 8:] = 5.0                                    # other values in the padding
    assert torch.allclose(TG.contrast_gate(x[:, :, :8], None), TG.contrast_gate(xp, v), atol=1e-6)
    net = randomize(net_of(refine="headg"), scale=0.5)
    s, f = torch.randn(1, 64), torch.randn(1, 4 * 3, 8, 8)
    flat = torch.full((1, 3, 8, 8), 0.3)
    with torch.no_grad():
        assert torch.allclose(net.refine_logit(s, f, None, flat), s)         # constant image: no residual
        assert not torch.allclose(net.refine_logit(s, f, None, x[:1, :, :8, :8]), s)


def test_image_head_starts_as_the_top_k_mean():
    net = net_of(img_head=True, valid_channel=True, c=4)
    X, Y, K = toy(n=4)
    Xin = torch.cat([X, torch.ones(4, 1, *X.shape[2:])], 1)
    with torch.no_grad():
        s = net(Xin)
        assert torch.allclose(net.image_logit(Xin, 16), TG.image_score(s, None, 16), atol=1e-6)
    q = TG.image_stats(torch.randn(2, 10), torch.randn(2, 3, 10), torch.ones(2, 10, dtype=torch.bool))
    assert q.shape == (2, 3 + 6)


def _padded(n=16):
    X, Y, K = toy(n=n, dtype=torch.float64)
    has = Y.flatten(1).amax(1) > 0
    lm = torch.zeros(n, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True; lm[~has] = True
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")
    Yp = F.pad(Y.float(), (0, 0, 0, 8)).to(Y.dtype)
    Vc = torch.zeros(n, 1, *Xp.shape[2:], dtype=Xp.dtype); Vc[:, :, :X.shape[2]] = 1
    return torch.cat([Xp, Vc], 1), Yp, K, lm


def test_packed_training_equals_separate_training(monkeypatch):
    """--em-all, --pyramid, --dilate and --refine headg in packed training give the separately trained model."""
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        X, Y, K = toy(n=12, dtype=torch.float64)
        kw = dict(steps=6, fraction=0.5, em_all=True, pyramid=2, dilate=True, refine="headg", trim=0.8)
        n1, _ = TG.train(X, Y, 0.5, 0, gn(**kw), "cpu", K)
        nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], gn(**kw), "cpu")
        s1, s2 = n1.state_dict(), nets[0].state_dict()
        worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                    if s1[k].is_floating_point())
        assert worst < 1e-6, worst
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("kw", [dict(img_head=True), dict(img_head=True, refine="headg", em_all=True, pyramid=2)])
def test_image_head_trains_with_mixed_supervision(kw):
    Xin, Yp, K, lm = _padded()
    a = gn(steps=6, fraction=1.0, valid_channel=True, mixed=True, lam_img=1.0, img_topk=0, **kw)
    a.labeled_mask = lm
    nets, _ = TG.train_pack({"A": (Xin.float(), Yp, K)}, [("A", 0), ("A", 1)], a, "cpu")
    for net in nets:
        assert net.nonfinite_steps == 0 and all(torch.isfinite(p).all() for p in net.parameters())
        sc = TG.head_image_scores(net, Xin.float(), "cpu", 16)
        assert sc.shape == (len(Xin),) and torch.isfinite(sc).all()
    with pytest.raises(SystemExit):
        TG.train(Xin.float(), Yp, 1.0, 0, a, "cpu", K)
    b = gn(steps=2, fraction=0.5, img_head=True)
    with pytest.raises(SystemExit):                       # no image labels
        TG.train_pack({"A": toy(n=8)}, [("A", 0)], b, "cpu")


def test_names():
    n = TG.result_name(gn(steps=6000, fraction=0.05, em_all=True, pyramid=3, dilate=True, img_head=True))
    assert "emall pyr3 dil imghead" in n
