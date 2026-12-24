"""The options of the tuning screen of GN-RX (scripts/train_gnrx.py), its numerical checks, and the screen itself
(scripts/gnrx_screen.py).

1. Every option keeps the start of the model: the untrained model is RX on the input with the robust background.
2. Without the decoder, a random start of the head gives the features their first gradient; with a zero head the
   features stay at zero (the reason for the reconstruction term in the default model).
3. The numerical checks pass on a trained model and fail when a hard check is violated.
4. The plan of the screen, and its rule on made-up results.
No data files are needed.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402


def gn(**kw):
    return args(model="gnrx", **kw)


# ------------------------------------------------------------------------------------ 1. the start of the model
def test_options_keep_the_start():
    X = toy(n=4)[0]
    torch.manual_seed(0)
    ref = TG.GNRXNet(3, "gnrx", "em").eval()
    with torch.no_grad():
        base = ref(X)
        for kw in (dict(head_mode="add"), dict(head_std=0.1), dict(head_mode="add", head_std=0.1)):
            torch.manual_seed(0)
            net = TG.GNRXNet(3, "gnrx", "em", **kw).eval()
            assert torch.allclose(net(X), base, atol=1e-4), kw    # f = 0: the head is zero on every input
    torch.manual_seed(0)
    a = TG.GNRXNet(3, "gnrx", "em", head_std=0.1, head_seed=3)
    torch.manual_seed(0)
    b = TG.GNRXNet(3, "gnrx", "em", head_std=0.1, head_seed=3)
    c = TG.GNRXNet(3, "gnrx", "em", head_std=0.1, head_seed=4)
    assert float(a.m.head.weight.abs().sum()) > 0 and float(a.m.head.bias.abs().sum()) == 0
    assert torch.equal(a.m.head.weight, b.m.head.weight) and not torch.equal(a.m.head.weight, c.m.head.weight)
    assert all(torch.equal(p, q) for p, q in zip(a.m.blocks.parameters(), b.m.blocks.parameters()))   # own stream
    assert float(TG.GNRXNet(3, "nohead", "em", head_std=0.1).m.proj[0].weight.abs().sum()) == 0


def test_sine_options():
    """--act mix and --sin-per-level: no new parameters, the untrained model is unchanged (f = 0 and sin 0 = 0),
    and after training the marked feature channels are bounded by 1."""
    X, Y, K = toy(n=16)
    torch.manual_seed(0)
    ref = TG.GNRXNet(3, "gnrx", "em", head_mode="center", trim=0.9)
    with torch.no_grad():
        base = ref.eval()(X)
        for kw in (dict(act="mix"), dict(sin_per_level=4), dict(act="mix", sin_per_level=8)):
            torch.manual_seed(0)
            net = TG.GNRXNet(3, "gnrx", "em", head_mode="center", trim=0.9, **kw).eval()
            assert net.n_parameters() == ref.n_parameters() and torch.equal(net(X), base), kw
    assert net.sin_mask.view(3, 8).all() and TG.GNRXNet(3, "gnrx", "em", sin_per_level=3).sin_mask.view(3, 8)[:, 5:].all()
    assert int(TG.GNRXNet(3, "gnrx", "em", sin_per_level=3).sin_mask.sum()) == 9
    y = TG.MixAct()(torch.linspace(-9, 9, 4 * 6).view(1, 4, 2, 3))
    assert torch.equal(y[:, :2], F.gelu(torch.linspace(-9, 9, 24).view(1, 4, 2, 3)[:, :2])) and float(y[:, 2:].abs().max()) <= 1
    with pytest.raises(ValueError):
        TG.GNRXNet(3, "gnrx", "em", sin_per_level=9)
    with pytest.raises(ValueError):
        TG.GNRXNet(3, "head", "em", sin_per_level=2)
    net, _ = TG.train(X, Y, 0.5, 0, gn(steps=30, head_mode="center", trim=0.9, sin_per_level=4, lr=3e-2), "cpu", K)
    with torch.no_grad():
        f, raw = net.feats(X), net.m.features(X)
    m = net.sin_mask.view(-1)
    assert float(raw.abs().max()) > 0 and float(f[:, m].abs().max()) <= 1 and torch.equal(f[:, ~m], raw[:, ~m])
    assert torch.equal(f[:, m], torch.sin(raw[:, m])) and torch.isfinite(net(X)).all()
    r = TG.numeric_checks(net, X, Y, "cpu")
    assert r["gate"], r


def test_head_add_cannot_go_below_minus_log2():
    X = toy(n=4)[0]
    torch.manual_seed(0)
    lin, add = TG.GNRXNet(3, "gnrx", "plain").eval(), TG.GNRXNet(3, "gnrx", "plain", head_mode="add").eval()
    add.load_state_dict(lin.state_dict())
    with torch.no_grad():
        for net in (lin, add):
            for p in net.m.proj:
                p.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(1))
            net.m.head.weight.fill_(-3.0)                         # a head that pushes strongly down
            net.m.head.bias.fill_(-2.0)
        nohead = TG.GNRXNet(3, "nohead", "plain").eval()
        nohead.load_state_dict({k: v for k, v in lin.state_dict().items() if "head" not in k})
        rx_only = nohead(X)                                       # a log(1 + u) - t of the same features
        assert float((lin(X) - rx_only).min()) < -3.0
        d = add(X) - rx_only
        assert float(d.min()) >= -math.log(2) - 1e-5 and float(d.max()) > 0.5       # bounded below, free above


def relative_nets(mode, ridge=TG.RIDGE, dtype=torch.float32):
    """A linear-head model and one with the given head mode, with the same random projections and head."""
    torch.manual_seed(0)
    lin = TG.GNRXNet(3, "gnrx", "em", ridge=ridge).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in lin.m.proj:
            p.weight.copy_(torch.randn(p.weight.shape, generator=g) * 0.5)
            p.bias.copy_(torch.randn(p.bias.shape, generator=g) * 0.5)
        lin.m.head.weight.copy_(torch.randn(lin.m.head.weight.shape, generator=g))
        lin.m.head.bias.fill_(-0.7)
    net = TG.GNRXNet(3, "gnrx", "em", ridge=ridge, head_mode=mode).eval()
    net.load_state_dict(lin.state_dict())
    return lin.to(dtype), net.to(dtype)


def test_relative_heads_on_a_flat_image():
    """center, white: on a flat image the head is its bias, so the logit is -t + bias whatever the image is; the
    linear head reads the absolute features there, which no training crop has."""
    flat = torch.stack([torch.full((3, 32, 32), v) for v in (0.3, -2.0, 40.0)])
    X = toy(n=4)[0]
    with torch.no_grad():
        for mode in ("center", "white", "addc"):
            torch.manual_seed(0)
            start, ref = TG.GNRXNet(3, "gnrx", "em", head_mode=mode).eval(), TG.GNRXNet(3, "gnrx", "em").eval()
            ref.load_state_dict(start.state_dict())
            assert torch.allclose(start(X), ref(X), atol=1e-4)                # untrained: the same RX
            lin, net = relative_nets(mode)
            want = float(-net.m.t + net.m.head.bias)
            if mode == "addc":                                                # softplus(bias) - log 2
                want = float(-net.m.t + torch.nn.functional.softplus(net.m.head.bias) - math.log(2))
            # float32: on a flat image the encoder output is constant only up to rounding, and that rounding varies
            # between positions by CPU and thread count (different convolution kernels at the border and inside);
            # GroupNorm divides it by sqrt(eps), about 300 per layer. Measured on an Intel Core Ultra 7 with 20
            # threads: up to 0.55 between runs (1e-6 on one thread of the same machine; 1e-4 on AMD and the cloud).
            # So float32 is only required to stay finite and below the decision (want is about -2); float64 is
            # exact. The contrast gate (--gate) removes the effect: no features without contrast.
            y32 = net(flat)
            assert bool(torch.isfinite(y32).all()) and float(y32.max()) < 0
            assert float((copy.deepcopy(net).double()(flat.double()) - want).abs().max()) < 1e-6
            assert float((lin(flat) - want).abs().max()) > 0.5                # the linear head: arbitrary values
            assert float((net(X) - lin(X)).abs().max()) > 0.1                 # and on textures the modes differ


def test_relative_heads_follow_the_background(float64=None):
    """center: a constant added to every feature vector changes nothing. white: neither does a rescaling of the
    features (up to the ridge; tested with a tiny ridge in float64). The linear head changes with both."""
    X = toy(n=3)[0].double()
    with torch.no_grad():
        lin, cen = relative_nets("center", dtype=torch.float64)
        base_l, base_c = lin(X), cen(X)
        for net in (lin, cen):
            for p in net.m.proj:
                p.bias.add_(1.5)                                              # f -> f + 1.5
        assert float((cen(X) - base_c).abs().max()) < 1e-8 and float((lin(X) - base_l).abs().max()) > 1.0
        lin, wh = relative_nets("white", ridge=1e-7, dtype=torch.float64)
        base_l, base_w = lin(X), wh(X)
        for net in (lin, wh):
            for p in net.m.proj:
                p.weight.mul_(3.0); p.bias.mul_(3.0)                          # f -> 3 f
        assert float((wh(X) - base_w).abs().max()) < 1e-3 and float((lin(X) - base_l).abs().max()) > 1.0


def test_ridge_and_d_options():
    X = toy(n=2)[0]
    Z = torch.randn(2, 400, 6, generator=torch.Generator().manual_seed(0)).double()
    for ridge in (0.01, 0.03, 0.1):
        info = {}
        TG.rx_image(Z, "em", lambda u: torch.log1p(u) - 1.4, ridge=ridge, info=info)
        ev = torch.linalg.eigvalsh(info["C"])
        assert float((ev[:, -1] / ev[:, 0]).max()) <= 6 / ridge + 1 + 1e-6      # the bound D / ridge + 1
    net = TG.GNRXNet(3, "gnrx", "em", d=4)
    assert net.m.df == 12 and net.n_parameters() == 18659
    assert TG.GNRXNet(3, "gnrx", "em", ridge=0.1).ridge == 0.1
    assert TG.GNRXNet(3, "head", "em", ridge=0.1).ridge == TG.RIDGE              # RX on the input: the paper's ridge
    with torch.no_grad():
        assert net.eval()(X).shape == (2, 32 * 32)


# ------------------------------------------------------------------------------------ 2. training options
def test_no_decoder_needs_a_random_head():
    X, Y, K = toy()
    stuck, _ = TG.train(X, Y, 0.25, 0, gn(steps=30, lam_r=0.0), "cpu", K)
    assert float(sum(p.weight.abs().sum() for p in stuck.m.proj)) == 0       # zero head, no decoder: f stays at zero
    net, hist = TG.train(X, Y, 0.25, 0, gn(steps=30, lam_r=0.0, head_std=0.1), "cpu", K)
    assert hist == [] and net.nonfinite_steps == 0                           # no reconstruction term
    assert float(sum(p.weight.abs().sum() for p in net.m.proj)) > 0          # the head starts the features


def test_a_max_and_d4_training():
    X, Y, K = toy()
    net, _ = TG.train(X, Y, 0.25, 0, gn(steps=3, a_max=0.7), "cpu", K)
    free, _ = TG.train(X, Y, 0.25, 0, gn(steps=3), "cpu", K)
    assert float(torch.exp(net.m.a0)) <= 0.7 + 1e-6 < float(torch.exp(free.m.a0))      # a starts at 1
    small, hist = TG.train(X, Y, 0.25, 0, gn(steps=12, d=4), "cpu", K)
    assert small.m.df == 12 and len(hist) >= 1
    for kw in (dict(head_mode="add"), dict(trim=0.9), dict(em_steps=2), dict(ridge=0.1)):
        n2, _ = TG.train(X, Y, 0.25, 0, gn(steps=8, **kw), "cpu", K)
        assert n2.nonfinite_steps == 0 and bool(torch.isfinite(TG.predict(n2, X[:2], "cpu")[0]).all())


def test_names_of_the_options(monkeypatch):
    import train_packed as TP
    monkeypatch.setitem(TP.ARCH, "width", 8)
    monkeypatch.setitem(TP.ARCH, "d", 8)
    n = lambda **kw: TG.result_name(gn(steps=3000, fraction=0.05, **kw))
    assert n() == "GN-RX (3 levels) w8 d8 EM RX 5%"
    assert n(ridge=TG.RIDGE, head_mode="linear", head_std=0.0, a_max=0.0) == n()
    names = [n(), n(head_mode="add"), n(head_std=0.1, lam_r=0.0), n(trim=0.9), n(em_steps=2), n(lam_r=0.03),
             n(lam_r=0.3), n(a_max=10.0), n(ridge=0.1), n(ridge=0.01)]
    assert len(set(names)) == len(names) and all(x.startswith("GN-RX (") and x.endswith(" 5%") for x in names)
    assert n(head_mode="add") == "GN-RX (3 levels) w8 d8 EM RX head+ 5%"
    assert n(head_mode="center") == "GN-RX (3 levels) w8 d8 EM RX head-c 5%"
    assert n(head_mode="white", head_lr=0.01) == "GN-RX (3 levels) w8 d8 EM RX head-w hlr0.01 5%"
    assert n(head_std=0.1, lam_r=0.0) == "GN-RX (3 levels) w8 d8 EM RX hstd0.1 R0 5%"
    assert n(act="mix", sin_per_level=0) == "GN-RX (3 levels) w8 d8 EM RX act-mix 5%"
    assert n(head_mode="center", trim=0.9, sin_per_level=4) == "GN-RX (3 levels) w8 d8 EM RX trim0.9 sin4 head-c 5%"
    assert n(act="gelu", sin_per_level=0) == n()


# ------------------------------------------------------------------------------------ 3. numerical checks
def test_numeric_checks_pass_and_fail():
    X, Y, K = toy()
    net, _ = TG.train(X, Y, 0.25, 0, gn(steps=30), "cpu", K)
    r = TG.numeric_checks(net, X, Y, "cpu", n64=8)
    assert r["gate"] and r["gate fails"] == [] and r["nonfinite scores"] == 0 and r["nonfinite steps"] == 0
    assert r["cond bound"] == 27 / TG.RIDGE + 1 and 1 < r["cond max"] <= 1.01 * r["cond bound"]
    assert r["f64 max logit diff"] < 0.05 and r["f64 AUPRC diff"] < 1e-3
    assert set(r["stress"]) == {"constant", "nearly constant", "saturated", "spike", "raw scale"}
    assert all(v["finite"] for v in r["stress"].values()) and r["stress"]["constant"]["flagged"] == 0
    assert net.info is None and next(net.parameters()).dtype == torch.float32      # the model is left as it was
    with torch.no_grad():
        net.m.head.bias.fill_(50.0)                               # everything is flagged, also a constant crop
    bad = TG.numeric_checks(net, X, Y, "cpu", n64=8)
    assert not bad["gate"] and "positions flagged on a constant crop" in bad["gate fails"]
    with torch.no_grad():
        net.m.head.bias.fill_(float("nan"))               # NaN weights: the covariance cannot be factorized
    bad = TG.numeric_checks(net, X, Y, "cpu", n64=8)
    assert not bad["gate"] and bad["gate fails"] == ["error in the forward pass on the test crops"] and net.info is None
    with torch.no_grad():
        net.m.head.bias.fill_(0.0)
        net.m.a0.fill_(float("inf"))                      # an infinite slope: non-finite scores
    net.nonfinite_steps = 3
    bad = TG.numeric_checks(net, X, Y, "cpu", n64=8)
    assert not bad["gate"] and bad["nonfinite steps"] == 3
    head = TG.GNRXNet(3, "head", "plain").eval()                  # in-crop RX of the paper: no covariance is kept
    assert TG.numeric_checks(head, X, Y, "cpu", n64=4)["cond max"] is None


def test_results_carry_checks_and_shift_validation(tmp_path, monkeypatch):
    X, Y, K = toy(n=8)
    for root, mean in (("sets", 0.0), ("base", 0.1)):
        d = tmp_path / root / "T"
        d.mkdir(parents=True)
        for split in ("train", "validation", "test"):
            torch.save({"X": X + mean, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)},
                       d / f"{split}.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--draft", "--sets", str(tmp_path / "sets"), "--out", str(tmp_path / "out"),
                                      "--materials", "T", "--seeds", "0", "--steps", "4", "--fraction", "0.5",
                                      "--head-mode", "add", "--d", "4", "--shift-val", str(tmp_path / "base"),
                                      "--smooth", "1", "2"])
    TG.main()
    res = json.loads((tmp_path / "out" / "T" / "results_s0.json").read_text(encoding="utf-8"))
    r = res["GN-RX (3 levels) w8 d4 EM RX head+ 4 steps 50%"]
    assert set(r["smooth"]) == {"1", "2"} and all(0 <= v["AUPRC"] <= 1 + 1e-6 and 0 <= v["validation AUPRC"] <= 1 + 1e-6
                                                  for v in r["smooth"].values())
    assert r["numeric"]["gate"] and 0 <= r["shift validation AUPRC"] <= 1 and r["head mode"] == "add" and r["d"] == 4
    assert "foreign" in r["validation per kind"] and "shift validation per kind" in r


def test_histogram_ap_and_extra_tests(tmp_path, monkeypatch):
    """The histogram AUPRC equals the exact one up to the bin width; --extra-test scores images of another size with
    the statistics of the training set."""
    from cnrx.evaluate import auprc
    g = torch.Generator().manual_seed(0)
    y = torch.rand(30, 1024, generator=g) < 0.05
    sc = torch.randn(30, 1024, generator=g) * 3 + y.float() * 4
    h = TG.HistAP()
    h.add(sc[:10], y[:10]); h.add(sc[10:], y[10:])
    assert abs(h.ap() - auprc(sc, y)) < 1e-3
    h = TG.HistAP()
    h.add((sc * 2).round() / 2, y)                           # ties: the same grouping as the exact value
    assert abs(h.ap() - auprc((sc * 2).round() / 2, y)) < 1e-9
    X, Y, K = toy(n=8)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.full((3,), 0.2), "train_std": torch.full((3,), 2.0)},
                   d / f"{split}.pt")
    Xb, Yb, _ = toy(n=4, side=48, seed=5)
    Yb[1] = 0; Yb[3] = 0
    torch.save({"X": Xb.half(), "Y": Yb}, tmp_path / "big_T.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--draft", "--sets", str(tmp_path / "sets"), "--out", str(tmp_path / "out"),
                                      "--materials", "T", "--seeds", "0", "--steps", "4", "--fraction", "0.5",
                                      "--head-mode", "center", "--extra-test", "48=" + str(tmp_path / "big_{mat}.pt")])
    TG.main()
    r = next(v for k, v in json.loads((tmp_path / "out" / "T" / "results_s0.json").read_text(encoding="utf-8")).items() if k != "chance")
    e = r["extra tests"]["48"]
    assert e["images"] == 4 and e["side"] == 48 and e["nonfinite"] == 0 and 0 <= e["AUPRC"] <= 1
    assert 0 <= e["flagged clean max"] <= 1 and e["clean images over half flagged"] in (0, 1, 2)
    assert "flagged clean max" in r["numeric"] and "clean crops over half flagged" in r["numeric"]
    torch.manual_seed(0)                                     # the same scores as a direct call with these statistics
    net = TG.GNRXNet(3, "gnrx", "em", head_mode="center").eval()
    direct = TG.extra_test(net, tmp_path / "big_T.pt", torch.full((3,), 0.2), torch.full((3,), 2.0), "cpu")
    with torch.no_grad():
        want = net((Xb.half().float() - 0.2) / 2.0)
    h = TG.HistAP()
    h.add(want, Yb.flatten(1))
    assert abs(direct["AUPRC"] - h.ap()) < 1e-12 and direct["flagged clean max"] == float((want[[1, 3]] > 0).float().mean(1).max())


# ------------------------------------------------------------------------------------ 4. the screen
# ------------------------------------------------------------------------------------ 5. the fast computations
def trained_like(dtype=torch.float64, **kw):
    """A model with non-zero projections and head (as after training), without training."""
    torch.manual_seed(0)
    net = TG.GNRXNet(3, kw.pop("model", "gnrx"), kw.pop("rx", "em"), **kw)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for q in list(net.m.proj.parameters()) + (list(net.m.head.parameters()) if hasattr(net.m, "head") else []):
            q.copy_(torch.randn(q.shape, generator=g) * 0.25)
        net.m.a0.fill_(1.2); net.m.t.fill_(3.0)
    return net.to(dtype)


def hard_images(dtype=torch.float64):
    x = torch.randn(5, 3, 32, 40, generator=torch.Generator().manual_seed(3)).to(dtype)
    x[0, :, 5:9, 5:9] += 4
    x[1] = x[1] * 50 + 120                               # raw scale
    x[2, :, 3, 3] = 1e4                                  # a spike
    x[3] = 0.3                                           # a flat image
    return x


def test_fast_computations_equal_the_reference(monkeypatch):
    """fast_logit (training, GPU) and block_logit (inference on a CPU) give the logits of the reference
    computation (rx_image and the head): to rounding in float64, values and gradients; in float32 the logits agree
    to 1e-3 on ordinary, raw-scale, spike and flat images. With blocks smaller than the image as well."""
    SETS = (dict(head_mode="center", trim=0.9, d=4), dict(), dict(model="nohead"), dict(rx="robust"),
            dict(rx="plain", head_mode="center"), dict(em_steps=2, head_mode="center"), dict(rx="plain"),
            dict(model="nohead", rx="robust", d=4), dict(head_mode="center", trim=0.9, d=4, rff=8),
            dict(rff=8, rff_scale=2.0), dict(head_mode="center", trim=0.9, d=4, block="ds", width=16))
    try:
        for kw in SETS:
            net, x = trained_like(**dict(kw)), hard_images()
            out, grad = {}, {}
            for mode in (False, "fused"):
                TG.FAST[0] = mode
                net.zero_grad()
                y = net(x)
                y.clamp(-20, 20).sum().backward()
                out[mode], grad[mode] = y.detach(), torch.cat([q.grad.flatten() for q in net.parameters() if q.grad is not None])
            assert float((out["fused"] - out[False]).abs().max()) < 1e-9, kw
            assert float((grad["fused"] - grad[False]).abs().max() / grad[False].abs().max()) < 1e-7, kw
            TG.FAST[0] = True
            for block in (1 << 20, 15 * 1024):           # one block; several blocks (the smallest allowed)
                monkeypatch.setattr(TG, "BLOCK", block)
                with torch.no_grad():
                    assert float((net(x) - out[False]).abs().max()) < 1e-9, (kw, block)
                    assert float((net(x[:1]) - out[False][:1]).abs().max()) < 1e-9, (kw, block)
            net32, x32 = trained_like(torch.float32, **dict(kw)), hard_images(torch.float32)
            with torch.no_grad():
                ys = []
                for mode in (False, "fused", True):
                    TG.FAST[0] = mode
                    ys.append(net32(x32))
                assert all(torch.isfinite(y).all() for y in ys)
                assert max(float((y - ys[0]).abs().max()) for y in ys[1:]) < 1e-3, kw
                assert max(float((y - out[False]).abs().max()) for y in ys) < 5e-2, kw       # float32 against float64
        net = trained_like(torch.float32, head_mode="center", trim=0.9, d=4)                 # the numerical checks
        net.info = {}
        with torch.no_grad():
            net(hard_images(torch.float32))
        assert net.info["C"].shape == (5, 15, 15)
    finally:
        TG.FAST[0] = True


def test_contrast_gate():
    """--gate tau: no features on an image without contrast, so every head gives the logit of RX on the input there
    (bias - t for a flat image); on an image with contrast nothing changes beyond 1e-5."""
    x = hard_images(torch.float32)
    near = 0.3 + 1e-6 * torch.randn(2, 3, 32, 40, generator=torch.Generator().manual_seed(5))
    for kw in (dict(head_mode="center", trim=0.9, d=4), dict(trim=0.9, d=4), dict(head_mode="add", trim=0.9, d=4)):
        ref, net = trained_like(torch.float32, **dict(kw)), trained_like(torch.float32, gate=1e-3, **dict(kw))
        with torch.no_grad():
            assert float(net.feats(x)[3].abs().max()) == 0 and float(net.feats(near).abs().max()) < 1e-3
            assert float(ref.feats(near).abs().max()) > 0.01                    # without the gate: full-size features
            y, yr = net(x), ref(x)
            assert float((y[[0, 1, 2, 4]] - yr[[0, 1, 2, 4]]).abs().max()) < 1e-4, kw
            flat = float(-net.m.t + net.m.head.bias) if kw.get("head_mode") != "add" else \
                float(-net.m.t + F.softplus(net.m.head.bias) - math.log(2))
            assert float((y[3] - flat).abs().max()) < 1e-5 and float((net(near) - flat).abs().max()) < 1e-2, kw
    assert TG.result_name(gn(steps=3000, fraction=0.05, gate=0.001)).endswith("EM RX gate0.001 5%")


def test_crop_batch_and_offsets():
    x = torch.randn(5, 3, 20, 24, generator=torch.Generator().manual_seed(0))
    oy, ox = torch.tensor([0, 4, 12, 3, 0]), torch.tensor([8, 0, 3, 16, 1])
    c = TG.crop_batch(x, oy, ox, 8)
    assert all(torch.equal(c[b], x[b, :, oy[b]:oy[b] + 8, ox[b]:ox[b] + 8]) for b in range(5))
    y = x[:, 0]
    assert torch.equal(TG.crop_batch(y, oy, ox, 8), c[:, 0])
    off = TG.crop_offsets(50, 8, 20, 24, 8, seed=3)
    assert off.shape == (50, 8, 2) and int(off[..., 0].max()) <= 12 and int(off[..., 1].max()) <= 16
    assert torch.equal(off, TG.crop_offsets(50, 8, 20, 24, 8, seed=3)) and not torch.equal(off, TG.crop_offsets(50, 8, 20, 24, 8, seed=4))
    with pytest.raises(ValueError):
        TG.crop_offsets(5, 8, 20, 24, 21, seed=0)
    assert TG.result_name(gn(steps=3000, fraction=0.05, crop=256)).endswith("EM RX crop256 5%")
    X, Y, K = toy(n=16)
    net, _ = TG.train(X, Y, 0.5, 0, gn(steps=5, crop=16, head_mode="center", trim=0.9, gate=1e-3), "cpu", K)
    with torch.no_grad():
        assert net(X).shape == (16, X.shape[-1] * X.shape[-2])         # whole images at test time


def test_pool2_is_max_pool2d():
    import train_cnrx as TC
    for shape in ((2, 8, 64, 64), (1, 5, 30, 46), (1, 3, 31, 46)):
        h = torch.randn(shape, generator=torch.Generator().manual_seed(0))
        h[0, 0, :4, :4] = 1.0                            # ties
        with torch.no_grad():
            assert torch.equal(TC.pool2(h), F.max_pool2d(h, 2))
        hg = h.clone().requires_grad_(True)
        assert TC.pool2(hg).grad_fn is not None and torch.equal(TC.pool2(hg), F.max_pool2d(h, 2))


# ------------------------------------------------------------------------------------ 6. packed training
def test_packed_training_gives_the_separate_models(monkeypatch, tmp_path):
    """train_pack: G models in one pass are the models of train(), each with its own start, labeled crops, batches,
    masks and clipping (float64: the two computations agree to rounding). Then the same through --pack."""
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        A, YA, KA = toy(n=24, seed=0, dtype=torch.float64)
        B, YB, KB = toy(n=24, seed=7, dtype=torch.float64)
        data, specs = {"A": (A, YA, KA), "B": (B, YB, KB)}, [("A", 0), ("B", 0), ("A", 1)]
        for kw in (dict(head_mode="center", trim=0.9, d=4), dict(), dict(model="nohead", rx="robust"),
                   dict(head_mode="center", trim=0.9, sin_per_level=4), dict(head_mode="center", d=4, act="mix"),
                   dict(trim=0.9, d=4, gate=1e-3), dict(head_mode="center", trim=0.9, d=4, gate=1e-3),
                   dict(head_mode="center", trim=0.9, d=4, gate=1e-3, crop=16, patch=8), dict(crop=24, patch=8, fraction=1.0),
                   dict(model="head", rx="em"), dict(head_mode="add", lam_r=0.0, head_std=0.1, fraction=1.0),
                   dict(head_mode="center", trim=0.9, d=4, rff=8),
                   dict(head_mode="center", trim=0.9, d=4, block="ds", width=16),
                   dict(head_mode="center", trim=0.9, d=4, refine="blur"),
                   dict(head_mode="center", trim=0.9, d=4, refine="conv"),
                   dict(head_mode="center", trim=0.9, d=4, refine="head", rff=8),
                   dict(head_mode="center", trim=0.9, d=4, refine="head0"),
                   dict(head_mode="center", trim=0.9, d=4, crop=16, patch=8, crop_defect=0.5)):
            kw = dict(dict(model="gnrx", steps=10), **kw)
            nets, hists = TG.train_pack(data, specs, args(**kw), "cpu")
            for (mat, seed), net, h in zip(specs, nets, hists):
                ref, hr = TG.train(*data[mat][:2], kw.get("fraction", 0.25), seed, args(**kw), "cpu", data[mat][2])
                s1, s2 = ref.state_dict(), net.state_dict()
                worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12))
                            for k in s1 if s1[k].is_floating_point())
                assert worst < 1e-6, (kw, mat, seed, worst)
                assert len(h) == len(hr) and all(abs(x - y) < 1e-3 for x, y in zip(h, hr)) and net.nonfinite_steps == 0
    finally:
        torch.set_default_dtype(torch.float32)


def test_pack_option_and_saved_weights(tmp_path, monkeypatch):
    X, Y, K = toy(n=16)
    for m, sh in (("T", 0.0), ("U", 0.3)):
        d = tmp_path / "sets" / m
        d.mkdir(parents=True)
        for split in ("train", "validation", "test"):
            torch.save({"X": X + sh, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    common = ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "T", "U", "--seeds", "0", "1", "--steps", "6",
              "--fraction", "0.5", "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1"]
    monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / "p"), "--pack", "3", "--save-weights"])
    TG.main()                                                # packs of 3 and 1
    monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / "s")])
    TG.main()
    for m in ("T", "U"):
        for sd in (0, 1):
            rp = next(v for k, v in json.loads((tmp_path / "p" / m / f"results_s{sd}.json").read_text(encoding="utf-8")).items() if k != "chance")
            rs = next(v for k, v in json.loads((tmp_path / "s" / m / f"results_s{sd}.json").read_text(encoding="utf-8")).items() if k != "chance")
            assert abs(rp["AUPRC"] - rs["AUPRC"]) < 2e-3 and rp["packed"] == 3 and "packed" not in rs
            # both paths record the same checks; after 6 steps the margin of a flat crop is tiny (bias - t is about
            # -0.05), so a few positions can be flagged by rounding on one path and not on the other
            np_, ns_ = rp["numeric"], rs["numeric"]
            assert set(np_) == set(ns_) and abs(np_["cond max"] - ns_["cond max"]) < 1e-2 * ns_["cond bound"]
            assert all(abs(np_["stress"][k]["flagged"] - ns_["stress"][k]["flagged"]) < 0.02 for k in ns_["stress"])
    w = sorted((tmp_path / "p" / "T" / "weights").glob("*_s0.pt"))
    assert len(w) == 1
    net = TG.load_weights(w[0])
    assert net.head_mode == "center" and net.m.df == 12 and net.trim == 0.9
    with torch.no_grad():
        s = net(X[:2])
    assert s.shape == (2, 32 * 32) and bool(torch.isfinite(s).all())


def test_trim_mask_equals_the_quantile_rule():
    """_trim_keep (k-th smallest value) selects the same positions as u <= torch.quantile(u, trim)."""
    g = torch.Generator().manual_seed(5)
    for N in (7, 64, 4096, 10007, 70000):
        u = torch.rand(3, N, generator=g)
        u[0, :N // 3] = 0.5                              # ties
        for trim in (0.9, 0.95, 0.5, 1.0):
            ref = u <= torch.quantile(u, trim, dim=1, keepdim=True)
            assert torch.equal(TG._trim_keep(u, trim), ref), (N, trim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_gram_and_cuda_graph_equal_the_plain_computation():
    """The chunked Gram matrix and the CUDA-graph inference (GNRXNet.infer) give the values of the plain calls."""
    g = torch.Generator().manual_seed(1)
    A = torch.randn(2, 15, 300 * 1024 + 77, generator=g, dtype=torch.float64).cuda()   # chunked: K >= 16
    ref = A @ A.transpose(1, 2)
    assert float((TG._gram(A, A) - ref).abs().max() / ref.abs().max()) < 1e-12
    for kw in (dict(head_mode="center", trim=0.9, d=4), dict(trim=0.9, d=4, gate=0.001)):
        net = trained_like(torch.float32, **kw).cuda().eval()
        for shape in ((50, 3, 64, 64), (1, 3, 384, 384), (1, 3, 200, 120)):
            x = torch.randn(*shape, generator=g).cuda()
            with torch.no_grad():
                y0 = net(x)
                y1, y2 = net.infer(x), net.infer(x * 0.5)
            assert float((y1 - y0).abs().max()) < 1e-4, (kw, shape)
            if shape[-1] > 64:                           # a change of an option is a new recording
                net.window = 64
                with torch.no_grad():
                    assert float((net.infer(x) - net(x)).abs().max()) < 1e-4, (kw, shape)
                net.window = 0
            with torch.no_grad():
                assert float((y2 - net(x * 0.5)).abs().max()) < 1e-4, (kw, shape)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_recorded_graphs_survive_copies():
    """A model with recorded CUDA graphs can be deep-copied (the copy records its own)."""
    net = trained_like(torch.float32, head_mode="center", trim=0.9, d=4).cuda().eval()
    x = torch.randn(2, 3, 64, 64).cuda()
    y = net.infer(x)
    twin = copy.deepcopy(net)
    assert "_graphs" not in twin.__dict__
    assert float((twin.infer(x) - y).abs().max()) < 1e-5


def test_rx_window_tiles_the_image():
    """--rx-window: window corners cover the image; a window at least as large as the image is the global RX; each
    window of a larger image is scored by the computation of its own crop (features of the whole image)."""
    assert TG._starts(256, 64) == [0, 64, 128, 192] and TG._starts(200, 64) == [0, 64, 128, 136]
    net = trained_like(torch.float32, head_mode="center", trim=0.9, d=4).eval()
    x = torch.randn(2, 3, 128, 96, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        y = net(x)
        net.window = 128
        assert torch.equal(net(x), y)
        net.window = 64
        yw = net(x).view(2, 128, 96)
        f = net.feats(x)
        a = torch.exp(net.m.a0)
        args = (a, net.m.t, net.m.head.weight.view(-1), net.m.head.bias, net.rx, net.trim, net.em_steps, net.ridge, True)
        tile = TG.block_logit(x[:, :, 64:, 32:].contiguous(), f[:, :, 64:, 32:].contiguous(), *args).view(2, 64, 64)
    assert float((yw[:, 64:, 32:] - tile).abs().max()) < 1e-5


def test_relu_and_silu_options():
    """--act relu / silu replace every GELU of the encoder; the untrained model is unchanged (f = 0)."""
    x = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    base = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center").eval()
    for act, kind in (("relu", torch.nn.ReLU), ("silu", torch.nn.SiLU)):
        torch.manual_seed(0)
        net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", act=act).eval()
        layers = [l for blk in net.m.blocks for l in blk]
        assert any(isinstance(l, kind) for l in layers) and not any(isinstance(l, torch.nn.GELU) for l in layers)
        with torch.no_grad():
            assert float((net(x) - base(x)).abs().max()) < 1e-6


def test_nonfinite_steps_are_skipped(monkeypatch):
    """A training step with a non-finite loss is skipped: the weights stay finite, and the step is counted."""
    X, Y, K = toy()
    X = X.clone()
    X[:] = float("nan")                                          # every step is non-finite
    torch.manual_seed(0)
    start = TG.build(3, gn(steps=3))
    net, _ = TG.train(X, Y, 1.0, 0, gn(steps=3), "cpu", K)
    assert net.nonfinite_steps == 3
    assert all(bool(torch.isfinite(p).all()) for p in net.parameters())
    assert all(torch.equal(p, q) for p, q in zip(net.m.proj.parameters(), start.m.proj.parameters()))
    nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], gn(steps=3, fraction=1.0), "cpu")
    assert all(n.nonfinite_steps == 3 and all(bool(torch.isfinite(p).all()) for p in n.parameters()) for n in nets)
    TG.SKIP_NONFINITE[0] = False                                 # the earlier behaviour: the weights become NaN
    try:
        bad, _ = TG.train(X, Y, 1.0, 0, gn(steps=3), "cpu", K)
    finally:
        TG.SKIP_NONFINITE[0] = True
    assert not all(bool(torch.isfinite(p).all()) for p in bad.parameters())


def test_rff_branch():
    """--rff m: z = [x; phi(x); f] with m fixed random Fourier features of the input (unit variance, the bandwidth of
    each image from its own channel variances, drawn per seed). Untrained, the score is the robust RX of [x; phi(x)];
    no parameters are added; the result name says so; the default (0) is the final model."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", rff=16, head_seed=3).double()
    base = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", head_seed=3).double()
    assert net.n_parameters() == base.n_parameters()
    xr = net.rx_input(x)
    assert xr.shape == (2, 19, 16, 16) and torch.equal(xr[:, :3], x)
    phi = xr[:, 3:]
    assert torch.isfinite(phi).all() and float(phi.abs().max()) <= 2 ** 0.5 + 1e-9 and float(phi.var()) > 0.05
    assert torch.allclose(net.rx_input(x * 5 + 2)[:, 3:], TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9,
                          head_mode="center", rff=16, head_seed=3).double().rx_input(x * 5 + 2)[:, 3:])
    assert torch.allclose(net.rx_input(x * 5)[:, 3:], phi, atol=1e-9)    # scale-free: the bandwidth follows the image
    other = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", rff=16, head_seed=4).double()
    assert not torch.allclose(other.rx_input(x)[:, 3:], phi)              # another seed, other frequencies
    m = net.m                                                           # f = 0 untrained: RX of [x; phi(x); 0]
    fn = lambda u: torch.exp(m.a0) * torch.log1p(u) - m.t + m.head.bias
    with torch.no_grad():
        Zn = torch.cat([xr, torch.zeros(2, 12, 16, 16, dtype=x.dtype)], 1).flatten(2).transpose(1, 2)
        ref = fn(TG.rx_image(Zn, "em", fn, trim=0.9, ridge=net.ridge))
        for fast in (False, "fused", True):
            TG.FAST[0] = fast
            assert float((net(x) - ref).abs().max()) < 1e-8, fast
    TG.FAST[0] = True
    a = gn(head_mode="center", trim=0.9, d=4, rff=32)
    assert " rff32" in TG.result_name(a) and " rff" not in TG.result_name(gn(head_mode="center", trim=0.9, d=4))
    assert TG.build(3, a).rff == 32 and TG.build(3, gn()).rff == 0


def test_depthwise_separable_blocks_and_smoothing():
    """--block ds: every 3 x 3 convolution of the encoder becomes a depthwise 3 x 3 and a pointwise 1 x 1 (the start
    is still RX on the input; the budget-matched widths of). --smooth: a Gaussian blur of the score maps that
    keeps their mean, leaves a constant map unchanged, and is the identity for sigma 0."""
    n = lambda w, b: TG.GNRXNet(3, "gnrx", "em", w, 4, 3, trim=0.9, head_mode="center", block=b).n_parameters()
    assert (n(8, "plain"), n(24, "ds"), n(16, "plain"), n(48, "ds")) == (18659, 21822, 73003, 79302)
    net = TG.GNRXNet(3, "gnrx", "em", 16, 4, 3, trim=0.9, head_mode="center", block="ds")
    convs = [m for m in net.m.blocks.modules() if isinstance(m, torch.nn.Conv2d)]
    assert all(m.kernel_size == (1, 1) or m.groups == m.in_channels for m in convs)
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():                                 # untrained: f = 0, the same score as the plain encoder
        ref = TG.GNRXNet(3, "gnrx", "em", 16, 4, 3, trim=0.9, head_mode="center")(x)
        assert float((net(x) - ref).abs().max()) < 1e-5
    a = gn(block="ds")
    assert " ds" in TG.result_name(a) and TG.build(3, a).block == "ds"
    s = torch.randn(3, 20, 24)
    assert torch.equal(TG.smooth_maps(s, 0), s)
    sm = TG.smooth_maps(s, 1.5)
    assert sm.shape == s.shape and sm.std() < s.std() and abs(float(sm.mean() - s.mean())) < 0.05
    assert torch.allclose(TG.smooth_maps(torch.full((1, 9, 9), 2.0), 2.0), torch.full((1, 9, 9), 2.0))


def test_ignore_positions_and_spectral_bank():
    """train(ignore=...): positions marked there are not taken as normal in the pixel loss (all-False ignore = no
    ignore, the same model); the spectral bank of scripts/hsi_gnrx_train.py gives small masks, one spectrum per
    anomaly as (c, 1, 1) in the standardized space times 255, and beta in [0, 0.7)."""
    import hsi_gnrx_train as HT
    torch.manual_seed(0)
    c, H = 5, 24
    raw = torch.rand(H * H, c, dtype=torch.float64) + 1.0
    mean, std = raw.mean(0), raw.std(0)
    M, S, B = HT.spectral_bank(raw, mean, std, 16, 30, seed=3)
    assert M.shape == (30, 16, 16) and S.shape == (30, c, 1, 1) and B.shape == (30,)
    assert bool(M.flatten(1).any(1).all()) and float(M.float().mean()) < 0.3 and float(B.max()) < 0.7
    X = ((raw.t().reshape(c, H, H) - mean.view(c, 1, 1)) / std.view(c, 1, 1)).float()[None]
    a = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(["--sa", "--steps", "3", "--crop", "16"])))
    a.device = "cpu"
    stats = (torch.zeros(c), torch.ones(c))
    run = lambda ig: TG.train(X, torch.zeros(1, H, H), 0.0, 0, a, "cpu", None, (M, S, B), stats, ig)[0].state_dict()
    s0, s1, s2 = run(None), run(torch.zeros(1, H, H, dtype=torch.bool)), run(torch.ones(1, H, H, dtype=torch.bool))
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    assert any(not torch.equal(s0[k], s2[k]) for k in s0 if s0[k].is_floating_point())


def test_orthogonal_and_low_rank_features():
    """--rff-kind orf: within a block of c directions the frequencies are orthogonal (all of them when m <= c);
    --rff-rank r: phi becomes its r leading principal components over the image, uncorrelated, unit variance."""
    net = TG.GNRXNet(40, "gnrx", "em", d=4, trim=0.9, head_mode="center", rff=16, rff_kind="orf")
    Wn = net.rff_W.double() / net.rff_W.double().norm(dim=1, keepdim=True)
    assert float((Wn @ Wn.T - torch.eye(16, dtype=Wn.dtype)).abs().max()) < 1e-6
    torch.manual_seed(0)
    x = torch.randn(2, 3, 24, 24, dtype=torch.float64)
    lr = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", rff=16, rff_rank=5).double()
    p = lr.rx_input(x)[:, 3:].flatten(2)
    assert p.shape == (2, 5, 576)
    C = (p - p.mean(2, keepdim=True)) @ (p - p.mean(2, keepdim=True)).transpose(1, 2) / 576
    assert torch.allclose(C, torch.eye(5, dtype=C.dtype).expand(2, 5, 5), atol=1e-8)
    with torch.no_grad():
        assert torch.isfinite(lr(x)).all()
    a = gn(rff=32, rff_kind="orf", rff_rank=8)
    assert " rff32 orf lr8" in TG.result_name(a) and TG.build(3, a).rff_rank == 8


def test_refine_variants(tmp_path):
    """--refine blur | conv | head: a learned spatial refinement of the logit map after the RX. Each starts as the
    identity (the untrained model is the robust RX on the input), adds 2 / 153 / 509 parameters, learns in training
    (packed training is covered by test_packed_training_gives_the_separate_models), keeps its weights through
    --save-weights, and appears in the result name. blur: the learned mix of Gaussian blurs of the logit map."""
    X, Y, K = toy()
    torch.manual_seed(0)
    base = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center").eval()
    for kind, extra in (("blur", 2), ("conv", 153), ("head", 509), ("head0", 504)):
        torch.manual_seed(0)
        net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", refine=kind).eval()
        assert net.n_parameters() - base.n_parameters() == extra
        with torch.no_grad():
            assert torch.equal(net(X), base(X)), kind                       # the identity at the start
        kw = dict(head_mode="center", trim=0.9, d=4, steps=30, refine=kind)
        tr, _ = TG.train(X, Y, 0.5, 0, gn(**kw), "cpu", K)
        moved = [float(p.abs().max()) for n_, p in tr.m.refine.named_parameters() if n_ in ("alpha", "c2.weight")]
        assert moved and max(moved) > 0, kind                               # the refinement learned
        assert tr.nonfinite_steps == 0 and torch.isfinite(tr(X)).all()
        assert f" ref-{kind}" in TG.result_name(gn(**kw))
        path = tmp_path / f"{kind}.pt"                                      # the format of --save-weights
        torch.save({"kind": "gnrx", "seed": 0, "channels": 3, "args": vars(gn(**kw)), "state": tr.state_dict()}, path)
        with torch.no_grad():
            assert torch.equal(TG.load_weights(path)(X), tr(X))
        with torch.no_grad():                                               # forward = score, then refine_logit
            f = tr.feats(X)
            assert torch.allclose(tr(X), tr.refine_logit(tr.score(X, f), f))
    assert " ref-" not in TG.result_name(gn(head_mode="center")) and not TG.build(3, gn()).refine
    s = torch.randn(2, 1, 20, 20)                                           # blur: alpha = (1, 0) is the sigma-1 blur
    r = TG.Refine("blur", 12)
    with torch.no_grad():
        r.alpha.copy_(torch.tensor([1.0, 0.0]))
        assert torch.allclose(r(s), TG.blur(s, 1.0), atol=1e-6)
        assert torch.allclose(TG.blur(s, 2.0)[:, 0], TG.smooth_maps(s[:, 0], 2.0), atol=1e-6)
    with pytest.raises(ValueError):
        TG.GNRXNet(3, "nohead", "em", refine="conv")
    with pytest.raises(ValueError):
        TG.Refine("median", 12)


# ------------------------------------------------------------------------------------ valid-pixel channel (padding)
def _pad_case(seed=0, B=2, c=3, df=12, h=13, w=11, H=24, W=16):
    """Random images of h x w inside H x W (other values arbitrary): x, f padded and cropped, and the mask."""
    g = torch.Generator().manual_seed(seed)
    xp = torch.randn(B, c, H, W, generator=g, dtype=torch.float64) * 3
    fp = torch.randn(B, df, H, W, generator=g, dtype=torch.float64)
    t, l = 5, 2
    v = torch.zeros(B, H, W, dtype=torch.bool)
    v[:, t:t + h, l:l + w] = True
    return xp, fp, v, (slice(t, t + h), slice(l, l + w))


def test_valid_positions_give_the_statistics_of_the_real_pixels():
    """fast_logit and rx_image with valid: the logits of the real positions equal those of the image cut to them
    (every head mode; plain, robust and EM RX), whatever the padded values are; trim_keep keeps real positions only."""
    xp, fp, v, (rs, cs) = _pad_case()
    xc, fc = xp[:, :, rs, cs].contiguous(), fp[:, :, rs, cs].contiguous()
    B, df = xp.shape[0], fp.shape[1]
    hw, hb = torch.randn(df, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64)
    a, t = torch.tensor(1.7, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    for mode in ("plain", "robust", "em"):
        for center in (False, True):
            ref = TG.fast_logit(xc, fc, a, t, hw, hb, mode, 0.9, 1, TG.RIDGE, center)
            out = TG.fast_logit(xp, fp, a, t, hw, hb, mode, 0.9, 1, TG.RIDGE, center, valid=v.flatten(1))
            got = out.view(B, *v.shape[1:])[:, rs, cs].reshape(B, -1)
            assert torch.allclose(got, ref, atol=1e-9), (mode, center)
            xp2 = xp.clone(); xp2[~v[:, None].expand_as(xp2)] = 1e3       # other padded values: same result
            out2 = TG.fast_logit(xp2, fp, a, t, hw, hb, mode, 0.9, 1, TG.RIDGE, center, valid=v.flatten(1))
            assert torch.allclose(out2.view(B, *v.shape[1:])[:, rs, cs].reshape(B, -1), ref, atol=1e-9)
    Zc = torch.cat([xc, fc], 1).flatten(2).transpose(1, 2)
    Zp = torch.cat([xp, fp], 1).flatten(2).transpose(1, 2)
    fn = lambda u: a * torch.log1p(u) - t
    for mode in ("plain", "robust", "em"):
        ref = TG.rx_image(Zc, mode, fn, 0.9)
        out = TG.rx_image(Zp, mode, fn, 0.9, valid=v.flatten(1))
        assert torch.allclose(out.view(B, *v.shape[1:])[:, rs, cs].reshape(B, -1), ref, atol=1e-9), mode
    u = torch.rand(B, v[0].numel(), dtype=torch.float64)
    keep = TG.trim_keep(u, 0.9, v.flatten(1))
    assert not keep[~v.flatten(1)].any()
    assert torch.equal(keep.view(B, *v.shape[1:])[:, rs, cs].reshape(B, -1),
                       TG._trim_keep(u.view(B, *v.shape[1:])[:, rs, cs].reshape(B, -1), 0.9))
    assert torch.equal(TG.trim_keep(u, 0.9), TG._trim_keep(u, 0.9))


def test_valid_channel_in_the_network():
    """GNRXNet(valid_channel=True) reads a fourth input channel: all ones gives the logits of the model without it;
    the RX statistics (and the bandwidth of phi) come from the real positions; build() counts the channel."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 24, 16, dtype=torch.float64)
    for kw in (dict(), dict(rff=8, rff_kind="orf"), dict(rff=8, rff_rank=3), dict(refine="conv")):
        torch.manual_seed(1)
        plain = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", **kw).double().eval()
        torch.manual_seed(1)
        vnet = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", valid_channel=True, **kw).double().eval()
        vnet.load_state_dict(plain.state_dict())
        with torch.no_grad():
            for p in vnet.m.proj.parameters():           # non-zero features
                p.normal_(0, 0.3)
            plain.load_state_dict(vnet.state_dict())
            ones = torch.cat([x, torch.ones(2, 1, 24, 16, dtype=x.dtype)], 1)
            for fast in (False, "fused", True):
                TG.FAST[0] = fast
                assert torch.allclose(vnet(ones), plain(x), atol=1e-9), (kw, fast)
            TG.FAST[0] = True
            vh = torch.zeros(2, 1, 24, 16, dtype=x.dtype); vh[:, :, 4:20, 2:14] = 1
            xi, _ = vnet.split_valid(torch.cat([x, vh], 1))
            f = vnet.feats(xi)                            # the RX of the real positions, the features as they are
            out = vnet.score(xi, f, vh[:, 0].flatten(1).bool())
            if not kw.get("rff"):
                ref = TG.fast_logit(x[:, :, 4:20, 2:14], f[:, :, 4:20, 2:14], torch.exp(vnet.m.a0), vnet.m.t,
                                    vnet.m.head.weight.view(-1), vnet.m.head.bias, "em", 0.9, 1, vnet.ridge, True)
                assert torch.allclose(out.view(2, 24, 16)[:, 4:20, 2:14].reshape(2, -1), ref, atol=1e-9)
    a = gn(valid_channel=True)
    assert TG.build(4, a).valid_channel and TG.build(4, a).c == 3 and not TG.build(3, gn()).valid_channel


def test_valid_channel_training_metrics_and_sets(tmp_path, monkeypatch):
    """Training with a valid channel: padded positions carry no loss, packed training gives the separate models, and the metrics read the real pixels; make_ksdd2_sets.pad_mirror
    mirrors the border and keeps the image."""
    import numpy as np
    import make_ksdd2_sets as KS
    X, Y, K = toy(n=16, dtype=torch.float64)
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")          # 8 padded rows below
    Yp = F.pad(Y.float(), (0, 0, 0, 8)).to(Y.dtype)
    V = torch.zeros(Xp.shape[0], 1, *Xp.shape[2:], dtype=Xp.dtype); V[:, :, :X.shape[2]] = 1
    X4 = torch.cat([Xp, V], 1)
    kw = dict(head_mode="center", trim=0.9, d=4, steps=12, valid_channel=True)
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        n1, _ = TG.train(X4, Yp, 0.5, 0, gn(**kw), "cpu", K)
        assert n1.nonfinite_steps == 0 and torch.isfinite(n1(X4)).all()
        nets, _ = TG.train_pack({"A": (X4, Yp, K)}, [("A", 0), ("A", 1)], gn(fraction=0.5, **kw), "cpu")
        s1, s2 = n1.state_dict(), nets[0].state_dict()
        worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                    if s1[k].is_floating_point())
        assert worst < 1e-6, worst
    finally:
        torch.set_default_dtype(torch.float32)
    monkeypatch.undo()
    s = torch.randn(3, 6, 5)
    Xv = torch.zeros(3, 4, 6, 5); Xv[:, 3, :4] = 1
    m = TG.real_only(s, Xv, True)
    assert torch.isnan(m[:, 4:]).all() and torch.equal(m[:, :4], s[:, :4]) and torch.equal(TG.real_only(s, Xv, False), s)
    Ys = torch.zeros(3, 6, 5); Ys[0, 1, 1] = 1
    m[0, 1, 1] = 50.0
    assert TG.image_ap(m, Ys) == 1.0
    img = np.arange(5 * 4 * 3, dtype=np.uint8).reshape(5, 4, 3)
    p, (t, l) = KS.pad_mirror(img, 8, 8)
    assert p.shape == (8, 8, 3) and np.array_equal(p[t:t + 5, l:l + 4], img)
    assert np.array_equal(p[t - 1, l:l + 4], img[1]) and np.array_equal(p[t:t + 5, l - 1], img[:, 1])   # mirrored
    with pytest.raises(ValueError):
        KS.pad_mirror(img, 4, 8)


def test_defect_offsets():
    """--crop-defect p: labeled crops of images with a defect get windows that hold the defect rows (all of them when
    they fit), with probability p; other crops keep their windows; p = 0 changes nothing."""
    Y = torch.zeros(6, 40, 10, dtype=torch.uint8)
    Y[0, 30:34, 2] = 1; Y[1, 2:5, 3] = 1; Y[2, 10:39, 1] = 1                # image 2: taller than the window
    off = TG.crop_offsets(50, 4, 40, 10, 8, 0)
    rows = torch.randint(6, (50, 4), generator=torch.Generator().manual_seed(1))
    assert torch.equal(TG.defect_offsets(off, rows, 2, Y, 8, 0.0, 0), off)
    new = TG.defect_offsets(off, rows, 2, Y, 8, 1.0, 0)
    assert torch.equal(new[:, 2:], off[:, 2:]) and torch.equal(new[..., 1], off[..., 1])
    for st in range(50):
        for b in range(2):
            i, o = int(rows[st, b]), int(new[st, b, 0])
            if i == 0:
                assert o <= 30 and o + 8 >= 34
            elif i == 1:
                assert o <= 2 and o + 8 >= 5
            elif i == 2:
                assert 10 <= o + 7 and o <= 38 and 0 <= o <= 32          # a part of the defect rows
            else:
                assert o == int(off[st, b, 0])
    half = TG.defect_offsets(off, rows, 2, Y, 8, 0.5, 0)
    changed = (half[:, :2, 0] != off[:, :2, 0]) & (rows[:, :2] < 3)
    assert 0 < int(changed.sum()) < int((rows[:, :2] < 3).sum())


def test_mixed_supervision(monkeypatch):
    """--mixed: balanced batches (half with a defect), the pixel loss on the labeled images and those without a defect
    only, the image loss on the top-k mean of the logits of the real positions; packed training gives the separate
    models (float64), with and without a valid channel."""
    Y = torch.zeros(10, 8, 8); Y[:4, 2, 2] = 1                # images 0-3 with a defect
    lab = torch.zeros(10, dtype=torch.bool); lab[1] = True    # pixel labels of image 1 (and the clean images)
    rows, pix, yi = TG.mixed_rows(Y, lab, 30, 6, torch.Generator().manual_seed(0))
    assert rows.shape == (30, 6) and bool((rows[:, :3] < 4).all()) and bool((rows[:, 3:] >= 4).all())
    assert pix.tolist() == [False, True, False, False] + [True] * 6 and yi.tolist() == [True] * 4 + [False] * 6
    with pytest.raises(SystemExit):
        TG.mixed_rows(torch.zeros(4, 8, 8), lab[:4], 3, 4, torch.Generator())
    z = torch.arange(12.0).view(1, 3, 4)
    v = torch.ones(1, 3, 4, dtype=torch.bool); v[0, 2] = False                     # the last row is padding
    assert float(TG.image_score(z, v, 2)) == 6.5 and float(TG.image_score(z, None, 1)) == 11.0
    assert TG.img_topk(gn(mixed=True)) == 16 and TG.img_topk(gn()) == 1 and TG.img_topk(gn(img_topk=4)) == 4
    s = torch.zeros(2, 4, 4); s[0, 0, :3] = torch.tensor([5.0, 4.0, float("nan")]); s[1, 1, 1] = 4.6
    assert TG.image_ap(s, (torch.arange(2) == 0).view(2, 1, 1).expand(2, 4, 4), 2) == 1.0     # 4.5 > 2.3
    assert TG.image_ap(s, (torch.arange(2) == 1).view(2, 1, 1).expand(2, 4, 4), 1) == 0.5     # 5.0 > 4.6
    X, Yt, K = toy(n=16, dtype=torch.float64)
    has = Yt.flatten(1).any(1)
    assert 0 < int(has.sum()) < 16
    lm = torch.zeros(16, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True        # one labeled defective image
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")
    Yp = F.pad(Yt.float(), (0, 0, 0, 8)).to(Yt.dtype)
    Vc = torch.zeros(16, 1, *Xp.shape[2:], dtype=Xp.dtype); Vc[:, :, :X.shape[2]] = 1
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        for Xin, Yin, kw in ((X, Yt, {}), (torch.cat([Xp, Vc], 1), Yp, dict(valid_channel=True, refine="head")),
                             (torch.cat([Xp, Vc], 1), Yp, dict(valid_channel=True, refine="head0"))):
            kw = dict(head_mode="center", trim=0.9, d=4, steps=10, mixed=True, lam_img=1.0, img_topk=0, **kw)
            a1 = gn(fraction=1.0, **kw); a1.labeled_mask = lm
            n1, _ = TG.train(Xin, Yin, 1.0, 0, a1, "cpu", K)
            assert n1.nonfinite_steps == 0
            a2 = gn(fraction=1.0, **kw); a2.labeled_mask = lm
            nets, _ = TG.train_pack({"A": (Xin, Yin, K)}, [("A", 0), ("A", 1)], a2, "cpu")
            s1, s2 = n1.state_dict(), nets[0].state_dict()
            worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                        if s1[k].is_floating_point())
            assert worst < 1e-6, (kw, worst)
            a3 = gn(fraction=1.0, **dict(kw, lam_img=0.0)); a3.labeled_mask = lm
            n3, _ = TG.train(Xin, Yin, 1.0, 0, a3, "cpu", K)                       # the image loss changes the model
            assert any(float((s1[k] - n3.state_dict()[k]).abs().max()) > 1e-8 for k in s1 if s1[k].is_floating_point())
    finally:
        torch.set_default_dtype(torch.float32)


def test_safe_head_centres_over_the_real_pixels():
    """--refine head0 with a valid channel: the means run over the real pixels, so an image that is constant on its
    real pixels gets the residual 0 there, whatever the (mirrored) padding holds; a model built on a padded set
    carries the flag."""
    torch.manual_seed(2)
    r = TG.Refine("head0", 12, valid=True)
    with torch.no_grad():
        for p_ in r.parameters():
            p_.normal_(0.0, 1.0)
    z = torch.randn(2, 13, 10, 8)
    v = torch.zeros(2, 1, 10, 8); v[:, :, 2:8, 1:7] = 1
    z[:, :, 2:8, 1:7] = torch.tensor([0.4] + [0.2] * 12).view(1, 13, 1, 1)      # constant on the real pixels
    with torch.no_grad():
        out = r(torch.cat([z, v], 1))
        assert torch.allclose(out[:, :, 4:6, 3:5], z[:, :1, 4:6, 3:5], atol=1e-6)   # 2 px from the padding: unchanged
    net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", refine="head0", valid_channel=True)
    assert net.m.refine.valid and not TG.GNRXNet(3, "gnrx", "em", d=4, refine="head0").m.refine.valid


def test_one_sort_metrics_equal_the_reference():
    """cnrx.evaluate.pixel_metrics (one sort, any order inside a block of ties) gives the values of auprc_and_kinds
    (stable mergesort) and auroc (rankdata): identical AP and per-kind AP, AUROC up to the last rounding; with many
    ties, non-finite scores, and labels of three kinds."""
    from cnrx.evaluate import auprc_and_kinds, auroc, pixel_metrics
    g = torch.Generator().manual_seed(3)
    for tied in (False, True):
        s = torch.randn(30000, generator=g)
        if tied:
            s = (s * 3).round() / 3
        s[::53] = float("nan")
        s[::71] = float("inf")
        Y = (torch.rand(30000, generator=g) < 0.04) | (s > 2.2)
        K = torch.where(Y, torch.randint(1, 4, (30000,), generator=g), torch.zeros(30000, dtype=torch.long))
        ap, kinds, roc = pixel_metrics(s.view(10, 50, 60), Y.view(10, 50, 60), K.view(10, 50, 60))
        ap0, kinds0 = auprc_and_kinds(s, Y, K)
        assert ap == ap0 and kinds == kinds0 and len(kinds) == 3
        assert abs(roc - auroc(s, Y)) < 1e-12
        assert pixel_metrics(s, Y, None, roc=False)[2] is None
    assert math.isnan(pixel_metrics(torch.randn(50), torch.zeros(50, dtype=torch.bool))[0])
    s64 = torch.tensor([1.0, 1.0 + 1e-12, 0.5, 0.2], dtype=torch.float64)      # distinct only in float64
    y64 = torch.tensor([0, 1, 0, 1], dtype=torch.bool)
    assert pixel_metrics(s64, y64)[0] == auprc_and_kinds(s64, y64)[0]
    assert abs(pixel_metrics(s64, y64)[2] - auroc(s64, y64)) < 1e-12


def test_image_ap_by_k_on_padded_images(tmp_path):
    """finish() of a model on padded images writes the validation image AP for every k of IMAGE_KS (the image score
    read with other k at inference), and the k of the configuration equals its own entry."""
    torch.manual_seed(0)
    n, H, W = 6, 24, 20
    X = torch.randn(n, 4, H, W)
    X[:, -1] = 0.0
    X[:, -1, 2:22, 1:19] = 1.0                                           # real pixels
    Y = torch.zeros(n, H, W, dtype=torch.long)
    Y[:3, 8:12, 6:10] = 1                                                # three images with a defect
    K = Y.clone()
    a = TG.finish_args(TG.build_parser(sets_required=False).parse_args(
        TG.expand_presets(["--final", "--mixed", "--steps", "0", "--no-checks", "--out", str(tmp_path)])))
    a.valid_channel = True
    net = TG.GNRXNet(3, "gnrx", "em", d=4, trim=0.9, head_mode="center", valid_channel=True).eval()
    d = {"test": (X, Y, K), "val": (X, Y, K), "stats": (torch.zeros(3), torch.ones(3))}
    TG.finish(a, net, [], 0.0, "M", 0, "name", d, "cpu")
    r = json.loads((tmp_path / "M" / "results_s0.json").read_text(encoding="utf-8"))["name"]
    byk = r["validation image AP by k"]
    assert list(byk) == [str(k) for k in TG.IMAGE_KS]
    assert byk["16"] == r["validation image AP top16"] and byk["1"] == r["validation image AP max"]
    assert r["image AP by k"]["16"] == r["image AP top16"] and list(r["image AP by k"]) == list(byk)


def test_area_rule_and_real_pixel_regularizers(monkeypatch):
    """--rho-rule data: rho = the largest anomaly share of the pixel-labelled training inputs as the model sees them
    (whole images, or the best S x S window with --crop, real pixels only) plus --rho-margin; clean pixel labels only
    give the margin; --sa uses the simulated masks. Total variation and the area use the real pixels only, so the
    padding cannot change them. The area hinge acts only on images with pixel labels (--mixed), packed training gives
    the separate models with the data rule, and the share of steps in which the hinge acted is recorded."""
    Y = torch.zeros(3, 10, 10); Y[0, :2, :5] = 1                                  # 10 of 100 pixels
    assert abs(TG.largest_share(Y) - 0.10) < 1e-12
    assert abs(TG.largest_share(Y, S=5) - 0.40) < 1e-12                           # best 5 x 5 window: 10 of 25
    v = torch.zeros(3, 10, 10, dtype=torch.bool); v[:, :5] = True                 # half of each image is real
    assert abs(TG.largest_share(Y, v) - 0.20) < 1e-12
    assert TG.largest_share(torch.zeros(4, 6, 6)) == 0.0
    lab = torch.tensor([False, True, True])                                       # only clean images labelled
    a = gn(rho_rule="data", rho_margin=0.02)
    assert abs(TG.area_rho(a, Y, lab) - 0.02) < 1e-12
    assert abs(TG.area_rho(a, Y, torch.tensor([True, False, False])) - 0.12) < 1e-12
    a.crop = 5
    assert abs(TG.area_rho(a, Y, torch.tensor([True, False, False])) - 0.42) < 1e-12
    assert abs(TG.area_rho(a, masks=torch.ones(2, 4, 4, dtype=torch.bool)) - 1.0) < 1e-12   # capped at 1
    assert TG.area_rho(gn(rho=0.1)) == 0.1
    P = torch.rand(2, 8, 6)
    vv = torch.zeros(2, 8, 6, dtype=torch.bool); vv[:, 1:7, 1:5] = True
    assert torch.allclose(TG.tv2d_real(P, torch.ones_like(vv)), TG.tv2d(P)) and torch.equal(TG.tv2d_real(P), TG.tv2d(P))
    P2 = P.clone(); P2[~vv] = torch.rand(int((~vv).sum()))                       # other values in the padding
    assert torch.allclose(TG.tv2d_real(P, vv), TG.tv2d_real(P2, vv)) and torch.allclose(TG.area_share(P, vv), TG.area_share(P2, vv))
    assert torch.allclose(TG.area_share(P, vv), P[:, 1:7, 1:5].mean((1, 2)))
    X, Yt, K = toy(n=16, dtype=torch.float64)
    has = Yt.flatten(1).amax(1) > 0
    lm = torch.zeros(16, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True; lm[~has] = True
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")
    Yp = F.pad(Yt.float(), (0, 0, 0, 8)).to(Yt.dtype)
    Vc = torch.zeros(16, 1, *Xp.shape[2:], dtype=Xp.dtype); Vc[:, :, :X.shape[2]] = 1
    Xin = torch.cat([Xp, Vc], 1)
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        kw = dict(head_mode="center", trim=0.9, d=4, steps=10, mixed=True, lam_img=1.0, img_topk=0, valid_channel=True,
                  rho_rule="data", rho_margin=0.02, lam_area=50.0)
        a1 = gn(fraction=1.0, **kw); a1.labeled_mask = lm
        n1, _ = TG.train(Xin, Yp, 1.0, 0, a1, "cpu", K)
        want = TG.largest_share(Yp[lm], Xin[lm, -1] > 0.5) + 0.02
        assert abs(n1.area_rho - want) < 1e-12 and len(n1.area_hinge_share) == 2
        assert all(0.0 <= s <= 1.0 for s in n1.area_hinge_share)
        a2 = gn(fraction=1.0, **kw); a2.labeled_mask = lm
        nets, _ = TG.train_pack({"A": (Xin, Yp, K)}, [("A", 0), ("A", 1)], a2, "cpu")
        s1, s2 = n1.state_dict(), nets[0].state_dict()
        worst = max(float((s1[k] - s2[k]).abs().max() / s1[k].abs().max().clamp(min=1e-12)) for k in s1
                    if s1[k].is_floating_point())
        assert worst < 1e-6, worst
        assert abs(nets[0].area_rho - want) < 1e-12 and nets[0].area_hinge_share == n1.area_hinge_share
    finally:
        torch.set_default_dtype(torch.float32)
    name = TG.result_name(gn(rho_rule="data", rho_margin=0.02, lam_tv=0.0, fraction=0.05))
    assert "rho-data+0.02" in name and "tv0" in name
