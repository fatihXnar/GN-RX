"""The round (12 GB only): --mixed-sa (simulated anomalies on the defect-free images
of mixed supervision, as SuperSimpleNet) and --refine-hidden (a wider refinement head); the input switches
--rff-only and --rff-map."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_gnrx as TG     # noqa: E402
import train_packed as TP   # noqa: E402
from test_gnrx import args, toy   # noqa: E402

BASE = dict(model="gnrx", head_mode="center", trim=0.9, d=4, width=8, refine="headg", steps=6, fraction=1.0)


def padded(n=16):
    X, Y, K = toy(n=n)
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")
    Yp = F.pad(Y.float(), (0, 0, 0, 8)).to(Y.dtype)
    Vc = torch.zeros(n, 1, *Xp.shape[2:]); Vc[:, :, :X.shape[2]] = 1
    has = Y.flatten(1).amax(1) > 0
    lm = torch.zeros(n, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True; lm[~has] = True
    return torch.cat([Xp, Vc], 1), Yp, K, lm


def bank(n, side):
    g = torch.Generator().manual_seed(0)
    return (torch.rand(n, side, side, generator=g) > 0.7, torch.randint(0, 255, (n, 3, side, side), dtype=torch.uint8,
                                                                       generator=g), torch.rand(n, generator=g) * 0.8)


def test_refine_hidden_parameters():
    TP.ARCH.update(width=8, d=4)
    n4 = TG.build(3, args(**BASE)).n_parameters()
    n16 = TG.build(3, args(**BASE, refine_hidden=16)).n_parameters()
    assert n4 == 19168 and n16 == 19168 + 12 * (13 * 9 + 1) + 12 * 9    # c1: 13 -> h with bias, c2: h -> 1
    assert "rh16" in TG.result_name(args(**BASE, refine_hidden=16)) and "rh" not in TG.result_name(args(**BASE))


def test_mixed_sa_trains_and_changes_the_models():
    Xin, Yp, K, lm = padded()
    st = {"A": (torch.zeros(3), torch.ones(3))}
    res = {}
    for p in (0.0, 1.0):
        a = args(**BASE, valid_channel=True, mixed=True, lam_img=1.0, img_topk=0, labeled_mask=lm, mixed_sa=p,
                 msa_bank=bank(6, max(Xin.shape[-2:])))
        nets, _ = TG.train_pack({"A": (Xin, Yp, K)}, [("A", 0), ("A", 1)], a, "cpu", None, st)
        for net in nets:
            assert net.nonfinite_steps == 0 and all(torch.isfinite(q).all() for q in net.parameters())
        res[p] = torch.cat([q.detach().flatten() for q in nets[0].parameters()])
    assert (res[0.0] - res[1.0]).abs().max() > 0


def test_mixed_sa_needs_mixed():
    X, Y, K = toy(n=8)
    a = args(**BASE, mixed_sa=0.5, msa_bank=bank(4, 32))
    try:
        TG.train_pack({"A": (X, Y, K)}, [("A", 0)], a, "cpu", None, {"A": (torch.zeros(3), torch.ones(3))})
    except SystemExit as e:
        assert "--mixed" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_rff_only_drops_x_from_the_rx():
    """--rff-only: z = [phi(x); f]; the untrained model is random-feature kernel RX with the robust
    background; no parameters added."""
    TP.ARCH.update(width=8, d=4)
    a = args(**BASE, rff=16)
    b = args(**BASE, rff=16, rff_only=True)
    torch.manual_seed(0); na = TG.build(5, a, 0)
    torch.manual_seed(0); nb = TG.build(5, b, 0)
    x = torch.randn(2, 5, 24, 24)
    assert na.rx_input(x).shape[1] == 5 + 16 and nb.rx_input(x).shape[1] == 16
    assert torch.allclose(na.rx_input(x)[:, 5:], nb.rx_input(x))
    assert na.n_parameters() == nb.n_parameters()
    with torch.no_grad():
        s = nb.eval()(x)
    assert s.numel() == 2 * 24 * 24 and torch.isfinite(s).all()
    assert "rffonly" in TG.result_name(b)
    try:
        TG.build(5, args(**BASE, rff_only=True), 0)
    except SystemExit as e:
        assert "--rff" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_rff_map_switches_the_rx_input_by_the_channel_count():
    """--rff-map m: m <= c gives z = [x; f], m > c gives z = [orf(x); f] with m features."""
    TP.ARCH.update(width=8, d=4)
    x = torch.randn(1, 6, 20, 20)
    for m, width in ((0, 6), (6, 6), (24, 24)):
        torch.manual_seed(0)
        net = TG.build(6, args(**BASE, rff_map=m), 0)
        assert net.rx_input(x).shape[1] == width
        assert bool(getattr(net, "rff_only", False)) == (m > 6)
        assert net.n_parameters() == 19168 + 8 * 9 * (6 - 3)          # the first convolution sees 6 channels
    assert "rffmap24" in TG.result_name(args(**BASE, rff_map=24))
    try:
        TG.build(6, args(**BASE, rff_map=24, rff=16), 0)
    except SystemExit as e:
        assert "--rff-map" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_the_two_switches_combine():
    """Context (--pyramid 3 --dilate) and the input map (--rff-map m > c) together: finite scores of the input size,
    no extra parameters (the user may try all four combinations on validation data)."""
    TP.ARCH.update(width=8, d=4)
    x = torch.randn(2, 5, 48, 48)                 # the context switch needs at least 45 pixels per side
    counts = set()
    for pyr, m in ((1, 0), (3, 0), (1, 20), (3, 20)):
        torch.manual_seed(0)
        net = TG.build(5, args(**BASE, pyramid=pyr, dilate=pyr > 1, rff_map=m), 0).eval()
        with torch.no_grad():
            s = net(x)
        s = s[0] if isinstance(s, tuple) else s
        assert s.numel() == 2 * 48 * 48 and torch.isfinite(s).all()
        counts.add(net.n_parameters())
    assert len(counts) == 1


def test_untrained_final_model_is_rx_with_the_paper_shrinkage():
    """Section III-D: with f = 0 and the head at zero, the final model (D = 3 + 12) with one background pass scores
    log(1 + u) - log 4 with u the RX of the input, shrinkage lambda c / D, times c / D."""
    import math
    from test_gnrx import toy
    TP.ARCH.update(width=8, d=4)
    X, _, _ = toy(n=4)
    torch.manual_seed(0)
    net = TG.build(3, args(**BASE, rx="plain"), 0).eval()
    with torch.no_grad():
        s = net(X)
    s = s[0] if isinstance(s, tuple) else s
    Xn = X.flatten(2).transpose(1, 2)
    u = TG.maha(Xn, *TG.wstats(Xn, torch.ones(Xn.shape[:2]), TG.RIDGE * 3 / 15))
    ref = torch.log1p(u * 3 / 15) - math.log(4.0)
    assert float((s.reshape(ref.shape) - ref).abs().max()) < 1e-3
