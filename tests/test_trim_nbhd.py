"""--trim-nbhd k: the positions are ranked for the trimming by their mean distance over a k x k
neighborhood. 0 (default) is the frozen model; the trimmed share is unchanged; the fused (fast_logit) and the
block (block_logit) computations agree; the reference rx_image refuses it (it has no image grid)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import args   # noqa: E402
from test_gnrx_screen import hard_images, trained_like   # noqa: E402


@pytest.fixture
def nb():
    old = TG.TRIM_NBHD[0]
    yield TG.TRIM_NBHD
    TG.TRIM_NBHD[0] = old
    TG.FAST[0] = True


def test_nbhd_rank_means_and_valid_positions(nb):
    u = torch.zeros(1, 25, dtype=torch.float64)
    u[0, 12] = 9.0                                           # one peak in the middle of a 5 x 5 image
    r = TG.nbhd_rank(u, (5, 5), k=3)
    assert abs(float(r[0, 12]) - 1.0) < 1e-12 and abs(float(r[0, 6]) - 1.0) < 1e-12   # 9 / 9 around it
    assert float(r[0, 0]) == 0.0
    assert torch.equal(TG.nbhd_rank(u, (5, 5), k=0), u) and torch.equal(TG.nbhd_rank(u, (5, 5), k=1), u)
    v = torch.ones(1, 25, dtype=torch.bool)
    v[0, :5] = False                                         # the first row is padding
    u2 = torch.arange(25, dtype=torch.float64)[None]
    r2 = TG.nbhd_rank(u2, (5, 5), v, k=3)
    # position (1, 0): real neighbors are rows 1-2, columns 0-1 -> mean of 5, 6, 10, 11
    assert abs(float(r2[0, 5]) - (5 + 6 + 10 + 11) / 4) < 1e-12
    with pytest.raises(ValueError):
        TG.nbhd_rank(u, (5, 5), k=2)


def test_build_sets_it_and_the_name(nb):
    base = dict(model="gnrx", head_mode="center", trim=0.9, d=4, refine="headg")
    TG.build(3, args(**base, trim_nbhd=3), 0)
    assert nb[0] == 3
    TG.build(3, args(**base), 0)
    assert nb[0] == 0
    assert " tn3" in TG.result_name(args(**base, trim_nbhd=3, steps=3000, fraction=0.05))


def test_fused_and_block_agree_and_reference_refuses(nb, monkeypatch):
    net, x = trained_like(head_mode="center", trim=0.9, d=4), hard_images()
    nb[0] = 3
    TG.FAST[0] = "fused"
    with torch.no_grad():
        fused = net(x)
    TG.FAST[0] = True
    for block in (1 << 20, 15 * 1024):
        monkeypatch.setattr(TG, "BLOCK", block)
        with torch.no_grad():
            assert float((net(x) - fused).abs().max()) < 1e-9, block
    TG.FAST[0] = False
    with pytest.raises(ValueError, match="trim-nbhd"):
        with torch.no_grad():
            net(x)


def test_it_changes_the_trimmed_set_but_not_its_size(nb):
    torch.manual_seed(0)
    u = torch.rand(2, 32 * 32, dtype=torch.float64)
    u.view(2, 32, 32)[:, 10:16, 10:16] += 3.0                # a blob of large distances
    keep0 = TG.trim_keep(u, 0.9)
    keep3 = TG.trim_keep(TG.nbhd_rank(u, (32, 32), k=3), 0.9)
    assert torch.equal(keep0.sum(1), keep3.sum(1))           # the same trimmed share
    assert not torch.equal(keep0, keep3)
    ring = torch.zeros(32, 32, dtype=torch.bool)
    ring[9:17, 9:17] = True; ring[10:16, 10:16] = False      # the border of the blob
    assert int((~keep3[0].view(32, 32))[ring].sum()) > int((~keep0[0].view(32, 32))[ring].sum())


def test_off_is_the_frozen_model(nb):
    net, x = trained_like(head_mode="center", trim=0.9, d=4), hard_images()
    nb[0] = 0
    with torch.no_grad():
        a = net(x)
    nb[0] = 1
    with torch.no_grad():
        b = net(x)
    assert torch.equal(a, b)
