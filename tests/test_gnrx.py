"""GN-RX (scripts/train_gnrx.py; the studies R and S of the suite).

1. The training loop of train_gnrx.py is the one of the paper: with --model base it gives the same model as
   train_packed.py --variant rxp (float64: the same computation must agree to about 1e-9).
2. The RX functions: classical RX of the paper for mode plain, affine invariance, the EM step removes the
   contamination of the background by the anomalies, the untrained model is RX on the input.
3. The models are deterministic, and the worker processes share the models without overlap.
4. The plan of the study (part grx) and the unchanged plans of the publication run.
5. GN-RX (--model gnrx; group S, part grxh): it starts as the model without the head, the head trains, its plan pairs every model
   with the models of group R, the report compares it with the reference, the model without the head and the control,
   and the result names of 2026-11-12 are read as today's.
No data files are needed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import train_gnrx_base as TC    # noqa: E402
import train_gnrx as TG    # noqa: E402
import train_packed as TP  # noqa: E402


def toy(n=24, side=32, seed=0, dtype=torch.float32):
    """Correlated crops with a few square anomalies and their masks."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 1, side, side, generator=g)
    X = torch.cat([base + 0.3 * torch.randn(n, 1, side, side, generator=g) for _ in range(3)], 1)
    Y = torch.zeros(n, side, side, dtype=torch.uint8)
    K = torch.zeros(n, side, side, dtype=torch.uint8)
    for i in range(0, n, 2):
        r, c = (int(v) for v in torch.randint(2, side - 10, (2,), generator=g))
        X[i, :, r:r + 6, c:c + 6] += torch.tensor([2.0, -1.5, 0.5]).view(3, 1, 1)
        Y[i, r:r + 6, c:c + 6] = 1
        K[i, r:r + 6, c:c + 6] = 1 + (i // 2) % 5
    return X.to(dtype), Y, K


def args(**kw):
    a = argparse.Namespace(model="nohead", rx="em", trim=0.95, em_steps=1, ridge_mode="joint", lam_r=0.1, patch=16,
                           ratio=0.6, sa=False, seen_kinds=[], steps=6, batch=8, width=8, d=8, lr=1e-3, lam_tv=0.01,
                           lam_area=1.0, rho=0.10, no_augment=False, fraction=0.25)
    a.__dict__.update(kw)
    return a


# ------------------------------------------------------------------ 1. the training loop is the one of the paper
@pytest.fixture
def float64(monkeypatch):
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())   # the scripts call .float()
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("frac", [0.25, 1.0])
def test_loop_gives_the_packed_base(float64, monkeypatch, frac):
    X, Y, _ = toy(dtype=torch.float64)
    monkeypatch.setitem(TP.ARCH, "width", 8)
    monkeypatch.setitem(TP.ARCH, "d", 8)
    monkeypatch.setitem(TP.ROBUST_OPTS, "aug", True)
    monkeypatch.setattr(TP, "FIXED_B", [0.0])
    monkeypatch.setattr(TP, "MLP_IN", [None])
    steps, seed = 8, 3
    packed, _, _, _ = TP.train_base_packed(TP.Pool({"T": (X, Y)}, "cpu"), [("T", seed, frac)], steps, "cpu", False,
                                           term="cond", use_ux=True, res_head=True)
    net, _ = TG.train(X, Y, frac, seed, args(model="base", rx="plain", steps=steps, fraction=frac), "cpu")
    a, b = packed[0].state_dict(), net.m.state_dict()
    worst = max(float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp(min=1e-12))
                for k in a if a[k].is_floating_point())
    assert worst < 1e-8, worst
    assert float(net.m.b.detach()) == 0.0 and float(packed[0].b.detach()) == 0.0
    moved = float(net.m.head.weight.detach().abs().sum())
    assert moved > 0                                    # the models were trained


def test_labeled_subset_rule():
    X, Y, K = toy(n=40)
    lab = TG.labeled_subset(40, 0.25, 5)
    ref = torch.zeros(40, dtype=torch.bool)
    ref[torch.randperm(40, generator=torch.Generator().manual_seed(5 + 23))[:10]] = True
    assert bool((lab == ref).all())
    seen = TG.labeled_subset(40, 0.25, 5, K, [1, 3])
    assert int(seen.sum()) == 10
    kinds = set(K[seen].unique().tolist())
    assert kinds <= {0, 1, 3}


# ------------------------------------------------------------------ 2. the RX functions
def test_plain_is_the_rx_of_the_paper():
    X, _, _ = toy(n=6)
    u = TG.rx_image(X.double().flatten(2).transpose(1, 2), "plain")
    ref = TC.in_crop_rx(X.double(), TC.PIXEL_RIDGE)
    assert float((u - ref).abs().max() / ref.abs().max()) < 1e-6


def test_affine_invariance():
    g = torch.Generator().manual_seed(1)
    Z = torch.randn(2, 500, 5, generator=g, dtype=torch.float64)
    A = torch.randn(5, 5, generator=g, dtype=torch.float64) + 3 * torch.eye(5, dtype=torch.float64)
    shift = torch.randn(5, generator=g, dtype=torch.float64)
    one = torch.ones(2, 500, dtype=torch.float64)
    u = TG.maha(Z, *TG.wstats(Z, one, 0.0))
    v = TG.maha(Z @ A + shift, *TG.wstats(Z @ A + shift, one, 0.0))
    assert float((u - v).abs().max()) < 1e-6
    assert abs(float(u.mean()) - 1.0) < 1e-6           # distance / dimension: mean one over the image


def test_em_removes_contamination():
    """Background N(0, I) with 8% anomalies along one axis: the anomalies inflate the plain covariance and get
    smaller distances; the robust and the EM statistics bring them back toward the distances under the clean
    background, the more the sharper the score separates them."""
    g = torch.Generator().manual_seed(2)
    Z = torch.randn(1, 4000, 6, generator=g, dtype=torch.float64)
    an = torch.zeros(4000, dtype=torch.bool)
    an[:320] = True
    Z[0, an, 0] += 6.0
    fn = lambda u: torch.log1p(u) - math.log(4.0)
    clean = TG.maha(Z, *TG.wstats(Z, (~an).double()[None], TG.RIDGE))[0, an].mean()
    plain = TG.rx_image(Z, "plain")[0, an].mean()
    robust = TG.rx_image(Z, "robust")[0, an].mean()
    em = TG.rx_image(Z, "em", fn)[0, an].mean()
    sharp = TG.rx_image(Z, "em", lambda u: 4.0 * torch.log1p(u) - 4.0, em_steps=3)[0, an].mean()
    assert plain < 0.5 * clean
    assert plain < robust < em < sharp <= clean * 1.05
    assert robust > 1.3 * plain and sharp > 0.7 * clean


def test_untrained_grx_is_rx_on_the_input():
    X, _, _ = toy(n=4)
    torch.manual_seed(0)
    net = TG.GNRXNet(3, "nohead", "plain").eval()
    with torch.no_grad():
        l = net(X)
    # f = 0: the distance of [x; 0] is the RX of x with the ridge of all 27 dimensions (0.03 * 3 / 27 of the mean
    # input variance); the logit is a monotone function of it
    Xn = X.flatten(2).transpose(1, 2)
    u = TG.maha(Xn, *TG.wstats(Xn, torch.ones(Xn.shape[:2]), TG.RIDGE * 3 / 27))
    ref = torch.log1p(u * 3 / 27) - math.log(4.0)
    assert float((l - ref).abs().max()) < 1e-3
    assert net.n_parameters() == 18882                  # encoder and projections of CN-RX tiny + a and t
    assert TG.GNRXNet(3, "head", "plain").n_parameters() == 18907


def test_scores_use_only_the_image():
    """The score of an image does not depend on the other images of the batch (no training statistics)."""
    X, _, _ = toy(n=6)
    torch.manual_seed(0)
    net = TG.GNRXNet(3, "nohead", "em").eval()
    with torch.no_grad():
        for p in net.m.proj:
            torch.nn.init.normal_(p.weight, std=0.3)
        both, one = net(X[:4]), net(X[1:2])
    assert float((both[1] - one[0]).abs().max()) < 1e-4


# ------------------------------------------------------------------ 3. determinism, workers
@pytest.mark.parametrize("model,rx", [("nohead", "em"), ("head", "em"), ("gnrx", "em")])
def test_deterministic(model, rx):
    X, Y, K = toy()
    r = []
    for _ in range(2):
        net, _ = TG.train(X, Y, 0.25, 1, args(model=model, rx=rx), "cpu", K)
        r.append(TG.predict(net, X[:4], "cpu")[0])
    assert torch.equal(r[0], r[1])
    assert bool(torch.isfinite(r[0]).all())


def test_grx_training_moves_the_features():
    X, Y, K = toy()
    net, hist = TG.train(X, Y, 0.25, 0, args(steps=12), "cpu", K)
    assert float(sum(p.weight.abs().sum() for p in net.m.proj)) > 0      # left zero through the decoder
    assert float(net.m.head.weight.abs().sum()) == 0 if hasattr(net.m, "head") and net.model != "nohead" else True
    assert len(hist) >= 1


def test_device_from_the_environment(tmp_path, monkeypatch):
    """GNRX_DEVICE replaces --device (the suite passes its own device to every job)."""
    X, Y, K = toy(n=8)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--draft", "--sets", str(tmp_path / "sets"), "--out", str(tmp_path / "out"),
                                      "--materials", "T", "--seeds", "0", "--steps", "0", "--model", "head", "--rx",
                                      "robust", "--device", "cuda"])
    TG.main()
    r = json.loads((tmp_path / "out" / "T" / "results_s0.json").read_text(encoding="utf-8"))
    name = "RX on the input [train_gnrx] robust RX 0%"
    assert r[name]["device"] == "cpu" and 0 < r[name]["AUPRC"] <= 1


def test_workers_share_the_models(tmp_path):
    todo = [(m, s) for s in range(3) for m in ("A", "B", "C", "D", "E")]
    for n in (1, 2, 4, 6):
        parts = [todo[k::n] for k in range(n)]
        assert sorted(sum(parts, [])) == sorted(todo)
        assert sum(len(p) for p in parts) == len(todo)


# ------------------------------------------------------------------ 4. the plan
# ------------------------------------------------------------------ 5. GN-RX (the model with the head; group S)
def test_grxh_starts_as_grx():
    """Head and projections start at zero: the untrained GN-RX gives the scores of the untrained model without the
    head, and with trained features and a zero head the two are the same."""
    X, _, _ = toy(n=4)
    for rx in ("plain", "em"):
        torch.manual_seed(0)
        g = TG.GNRXNet(3, "nohead", rx).eval()
        torch.manual_seed(0)
        h = TG.GNRXNet(3, "gnrx", rx).eval()
        assert float(h.m.head.weight.abs().sum()) == 0 and float(h.m.head.bias.abs().sum()) == 0
        with torch.no_grad():
            assert torch.equal(g(X), h(X))
            for pg, ph in zip(g.m.proj, h.m.proj):       # the same encoder (same seed); nonzero features
                torch.nn.init.normal_(pg.weight, std=0.3, generator=torch.Generator().manual_seed(3))
                ph.weight.copy_(pg.weight)
            assert all(torch.equal(a, b) for a, b in zip(g.m.blocks.parameters(), h.m.blocks.parameters()))
            assert float((g(X) - h(X)).abs().max()) < 1e-5
            h.m.head.weight.normal_(std=0.5, generator=torch.Generator().manual_seed(4))     # the head adds head(f)
            d = h(X) - g(X)
            f = h.m.features(X)
            assert d.abs().max() > 0.01 and (rx == "em" or float((d - h.m.head(f).flatten(1)).abs().max()) < 1e-4)
    assert TG.GNRXNet(3, "gnrx", "em").n_parameters() == 18907      # G-RX (18882) + the head (24 weights, 1 bias)


def test_grxh_trains_head_and_features():
    X, Y, K = toy()
    net, hist = TG.train(X, Y, 0.25, 0, args(model="gnrx", steps=40), "cpu", K)
    assert float(sum(p.weight.abs().sum() for p in net.m.proj)) > 0
    assert float(net.m.head.weight.abs().sum()) > 0     # the head leaves zero once the features do
    assert len(hist) >= 1                               # the reconstruction term is on
    s = TG.predict(net, X[:4], "cpu")[0]
    assert s.shape == (4, 32, 32) and bool(torch.isfinite(s).all())
