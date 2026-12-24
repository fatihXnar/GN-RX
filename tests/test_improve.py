"""Training options (2026-11-16): the moving average of the weights (--ema), the cosine learning rate
(--lr-sched), anomalies in feature space (--feat-noise, after SimpleNet / SuperSimpleNet), and the dilated, distance-
weighted pixel targets of Bozic et al. (--mask-dilate, --dist-weight). All are off by default and packed-only.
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


def test_edge_targets_follow_bozic():
    Y = torch.zeros(2, 20, 20, dtype=torch.uint8)
    Y[0, 5:10, 5:12] = 1                                   # one region
    Y[0, 15:17, 2:4] = 1                                   # a second, small one
    t = TG.edge_targets(Y)                                 # no option: the plain labels
    assert torch.equal(t, Y.float())
    d = TG.edge_targets(Y, dilate=3)                       # a 3 x 3 square grows every region by one pixel
    assert torch.equal(d[0] > 0, F.max_pool2d(Y[None].float()[:, :1], 3, 1, 1)[0, 0] > 0)
    assert d[1].sum() == 0 and set(d.unique().tolist()) <= {0.0, 1.0}
    w = TG.edge_targets(Y, p=2.0)
    from scipy import ndimage
    dt = ndimage.distance_transform_edt(Y[0].numpy() > 0)
    r1 = Y[0].numpy() > 0
    r1[15:17] = False                                      # the first region only
    want = (dt[r1] / dt[r1].max()) ** 2
    assert torch.allclose(w[0][torch.from_numpy(r1)], torch.from_numpy(want).float())
    assert float(w[0][15:17, 2:4].max()) == 1.0            # each region normalized by its own largest distance
    assert (w[0][Y[0] > 0] > 0).all() and (w[0][Y[0] == 0] == 0).all()
    v = torch.ones(2, 20, 20, dtype=torch.bool); v[:, :, 10:] = False
    assert (TG.edge_targets(Y, dilate=5, valid=v)[:, :, 10:] == 0).all()   # never into the padding
    assert torch.allclose(TG.edge_targets(Y, p=2.0, max_val=3.0), 3 * w)    # their KSDD2 scale
    with pytest.raises(SystemExit):
        TG.edge_targets(Y, dilate=4)


def test_lr_factor_and_feature_masks():
    a = gn(steps=100, lr_sched="cosine")
    assert TG.lr_factor(a, 0) == 1.0 and abs(TG.lr_factor(a, 100) - 0.05) < 1e-12
    assert abs(TG.lr_factor(a, 50) - 0.525) < 1e-12 and TG.lr_factor(gn(steps=100), 70) == 1.0
    B = TG.feature_mask_bank(40, 70, n=16)
    assert B.shape == (16, 40, 70) and B.dtype == torch.bool
    assert torch.equal(B, TG.feature_mask_bank(40, 70, n=16))          # fixed seed
    assert 0.0 < B.float().mean() < 0.5


def test_options_are_packed_only_and_named():
    X, Y, K = toy(n=8)
    for kw in (dict(ema=0.99), dict(lr_sched="cosine"), dict(feat_noise=0.5, feat_noise_p=0.5), dict(mask_dilate=3),
               dict(dist_weight=2.0)):
        with pytest.raises(SystemExit):
            TG.train(X, Y, 0.5, 0, gn(steps=2, **kw), "cpu", K)
    name = TG.result_name(gn(steps=6000, fraction=0.05, ema=0.999, lr_sched="cosine", feat_noise=0.5, feat_noise_p=0.5,
                             mask_dilate=15, dist_weight=2.0, dist_max=3.0))
    assert "ema0.999 cos fn0.5p0.5 dil15 dw2m3" in name
    assert "ema" not in TG.result_name(gn(steps=6000, fraction=0.05))


@pytest.mark.parametrize("kw", [dict(), dict(ema=0.9), dict(lr_sched="cosine"), dict(feat_noise=1.0, feat_noise_p=1.0),
                                dict(mask_dilate=3, dist_weight=2.0)])
def test_packed_training_with_each_option(kw):
    X, Y, K = toy(n=12)
    nets, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0), ("A", 1)], gn(steps=8, fraction=0.5, **kw), "cpu")
    for net in nets:
        assert net.nonfinite_steps == 0
        assert all(torch.isfinite(p).all() for p in net.parameters())
        with torch.no_grad():
            assert torch.isfinite(net(X[:2])).all()


def test_ema_gives_the_average_and_feature_noise_changes_training():
    X, Y, K = toy(n=12)
    torch.manual_seed(0)
    plain, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5), "cpu")
    avg, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5, ema=0.999), "cpu")
    p0 = dict(plain[0].named_parameters())
    diff = [float((p - p0[k]).abs().max()) for k, p in avg[0].named_parameters() if p.requires_grad]
    assert max(diff) > 0                                   # the averaged weights differ from the last ones
    fz, _ = TG.train_pack({"A": (X, Y, K)}, [("A", 0)], gn(steps=6, fraction=0.5, feat_noise=1.0, feat_noise_p=1.0),
                          "cpu")
    pf = dict(fz[0].named_parameters())
    assert max(float((pf[k] - p).abs().max()) for k, p in p0.items()) > 0
    sa = TG.edge_targets(Y, dilate=3)                      # the same targets with or without the options off
    assert torch.equal(TG.edge_targets(Y), Y.float()) and sa.sum() > Y.sum()


@pytest.mark.parametrize("kw", [dict(feat_noise=0.5, feat_noise_p=1.0), dict(mask_dilate=3, dist_weight=2.0),
                                dict(ema=0.999, lr_sched="cosine"), dict(sa=True, feat_noise=0.5, feat_noise_p=1.0)])
def test_options_on_padded_images_with_mixed_supervision(kw):
    """The KolektorSDD2 setting: padded images with a valid-pixel channel, image labels for all, pixel labels for some
    (and once simulated anomalies with feature noise on top)."""
    X, Y, K = toy(n=16)
    has = Y.flatten(1).amax(1) > 0
    lm = torch.zeros(16, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True; lm[~has] = True
    Xp = F.pad(X, (0, 0, 0, 8), mode="reflect")
    Yp = F.pad(Y.float(), (0, 0, 0, 8)).to(Y.dtype)
    Vc = torch.zeros(16, 1, *Xp.shape[2:]); Vc[:, :, :X.shape[2]] = 1
    Xin = torch.cat([Xp, Vc], 1)
    sa = kw.pop("sa", False)
    a = gn(steps=6, fraction=1.0, valid_channel=True, **kw)
    if sa:
        bank = (torch.rand(10, *Xp.shape[2:]) > 0.7, torch.randint(0, 255, (10, 3, *Xp.shape[2:]), dtype=torch.uint8),
                torch.rand(10))
        a.sa, a.fraction = True, 0.0
        nets, _ = TG.train_pack({"A": (Xin, Yp * 0, K)}, [("A", 0), ("A", 1)], a, "cpu", bank,
                                {"A": (torch.zeros(4), torch.ones(4))})
    else:
        a.mixed, a.lam_img, a.img_topk, a.labeled_mask = True, 1.0, 0, lm
        nets, _ = TG.train_pack({"A": (Xin, Yp, K)}, [("A", 0), ("A", 1)], a, "cpu")
    for net in nets:
        assert net.nonfinite_steps == 0 and all(torch.isfinite(p).all() for p in net.parameters())
