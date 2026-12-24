"""--crop-rows: GN-RX trained on windows of whole rows (e.g. 504 x 648 of KolektorSDD's
504 x 1288, so that a model trains on an 8 GB GPU), tested on whole images. With --mixed: pixel-labelled defects
inside the window, a window's image label from its own mask, and for a defective image with an image label only the
half chosen by the current model's image score (or at random)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402

BASE = dict(model="gnrx", head_mode="center", trim=0.9, d=4, refine="headg")


def test_rectangular_windows_are_slices():
    x = torch.randn(3, 2, 10, 7)
    oy, ox = torch.tensor([0, 3, 6]), torch.tensor([0, 0, 0])
    w = TG.crop_batch(x, oy, ox, 4, 7)                     # whole rows
    for b in range(3):
        assert torch.equal(w[b], x[b, :, oy[b]:oy[b] + 4])
    w2 = TG.crop_batch(x, oy, torch.tensor([1, 2, 3]), 4, 3)
    assert torch.equal(w2[1], x[1, :, 3:7, 2:5])
    assert torch.equal(TG.crop_batch(x, oy, ox, 4), TG.crop_batch(x, oy, ox, 4, 4))   # square as before
    off = TG.crop_offsets(5, 3, 10, 7, 4, 0, 7)
    assert off.shape == (5, 3, 2) and int(off[..., 1].abs().sum()) == 0 and int(off[..., 0].max()) <= 6
    with pytest.raises(ValueError):
        TG.crop_offsets(1, 1, 10, 7, 11, 0, 7)


def test_masks_of_image_labelled_images_never_place_a_window():
    Y = torch.zeros(2, 20, 4)
    Y[0, 15:17] = 1                                        # image 0: pixel-labelled defect at rows 15-16
    Y[1, 15:17] = 1                                        # image 1: same defect, image label only
    rows = torch.tensor([[0, 1]] * 50)
    off = torch.zeros(50, 2, 2, dtype=torch.long)
    ok = torch.tensor([True, False])
    new = TG.defect_offsets(off, rows, 2, Y, 8, 1.0, 0, ok)
    assert ((new[:, 0, 0] >= 9) & (new[:, 0, 0] <= 12)).all()    # windows [o, o + 8) holding rows 15-16
    assert (new[:, 1, 0] == 0).all()                             # unchanged: its mask is not read


def _padded_mixed(n=16):
    X, Y, K = toy(n=n)
    X, Y = torch.cat([X, X.flip(2)], 2), torch.cat([Y, Y.flip(1)], 1)     # 64 x 32: two halves of 32 rows
    has = Y.flatten(1).amax(1) > 0
    lm = torch.zeros(n, dtype=torch.bool); lm[has.nonzero()[0, 0]] = True; lm[~has] = True
    Vc = torch.ones(n, 1, *X.shape[2:]); Vc[:, :, -4:] = 0                 # four padded rows at the bottom
    return torch.cat([X, Vc], 1), Y * Vc[:, 0].to(Y.dtype), K, lm


@pytest.mark.parametrize("pick", ["score", "random"])
def test_row_windows_train_with_mixed_supervision(pick):
    Xin, Y, K, lm = _padded_mixed()
    a = args(**BASE, steps=6, fraction=1.0, valid_channel=True, crop_rows=32, crop_pick=pick, pack=2)
    a.mixed, a.lam_img, a.img_topk, a.labeled_mask = True, 1.0, 16, lm
    nets, _ = TG.train_pack({"A": (Xin, Y, K)}, [("A", 0), ("A", 1)], a, "cpu")
    for net in nets:
        assert net.nonfinite_steps == 0 and all(torch.isfinite(p).all() for p in net.parameters())
        with torch.no_grad():                              # whole images at test
            out = net(Xin[:2])
        s = out[0] if isinstance(out, tuple) else out
        assert s.reshape(2, -1).shape[1] == Xin.shape[-2] * Xin.shape[-1] and torch.isfinite(s).all()


def test_row_windows_change_only_the_window():
    """Without --crop-rows the packed run is unchanged; with it the training differs (other windows)."""
    Xin, Y, K, lm = _padded_mixed()
    out = []
    for r in (0, 32):
        a = args(**BASE, steps=3, fraction=1.0, valid_channel=True, crop_rows=r, pack=1)
        a.mixed, a.lam_img, a.img_topk, a.labeled_mask = True, 1.0, 16, lm
        torch.manual_seed(0)
        nets, _ = TG.train_pack({"A": (Xin, Y, K)}, [("A", 0)], a, "cpu")
        out.append(torch.cat([p.detach().flatten() for p in nets[0].parameters()]))
    assert not torch.equal(out[0], out[1])


def test_options():
    p = TG.build_parser(sets_required=False)
    a = p.parse_args(["--crop-rows", "648", "--crop-pick", "random"])
    assert a.crop_rows == 648 and a.crop_pick == "random"
    assert p.parse_args([]).crop_rows == 0 and p.parse_args([]).crop_pick == "score"
