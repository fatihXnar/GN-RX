"""Learned smoothing of the score map (train_gnrx.py --learn-blur, 25 Nov 2026): a Gaussian blur of the final logit
map whose width sigma = B x sigmoid(u) is learned, bounded in (0, B), and is the identity as sigma goes to 0."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG  # noqa: E402
from test_postproc import FROZEN, make_sets, train  # noqa: E402


def test_blur_kernel():
    s = torch.randn(2, 1, 40, 30)
    tiny = TG.learned_blur(s, torch.tensor(0.05), 16)
    assert torch.allclose(tiny, s, atol=1e-6)                       # sigma near 0: no smoothing
    ref = TG.smooth_maps(s[:, 0], 4.0)
    out = TG.learned_blur(s, torch.tensor(4.0), 8)[:, 0]               # radius 2 sigma, as smooth_maps
    assert torch.allclose(out, ref, atol=1e-5)                       # the same Gaussian
    c = torch.full((1, 1, 20, 20), 2.0)
    assert torch.allclose(TG.learned_blur(c, torch.tensor(3.0), 16), c)                  # small map: radius cut
    sg = torch.tensor(1.0, requires_grad=True)
    TG.learned_blur(s, sg, 16).pow(2).sum().backward()
    assert sg.grad is not None and float(sg.grad.abs()) > 0                              # learnable


def test_bounds_and_refuse():
    a = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(FROZEN + ["--learn-blur", "8"])))
    net = TG.build(4, a, 0)
    sg = float(net.m.refine.sigma())
    assert abs(sg - TG.LEARN_BLUR_START) < 1e-5
    with torch.no_grad():
        net.m.refine.blur_u.fill_(50.0)
    assert float(net.m.refine.sigma()) <= 8.0
    with torch.no_grad():
        net.m.refine.blur_u.fill_(-50.0)
    assert float(net.m.refine.sigma()) >= 0.0
    base = TG.build(4, TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(FROZEN))), 0)
    assert net.n_parameters() == base.n_parameters() + 1 and "m.refine.blur_u" not in base.state_dict()
    bad = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(["--final", "--learn-blur", "8"])))
    with pytest.raises(SystemExit):
        TG.build(4, bad, 0)


def test_trains_and_records_sigma(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "lb", seeds=("0", "1"), extra=("--learn-blur", "8"))
    R = json.loads((tmp_path / "lb" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))
    name = next(k for k in R if k.startswith("GN-RX"))
    assert " lblur8" in name and 0 < R[name]["learned blur sigma"] < 8
    w = next((tmp_path / "lb" / "KSDD" / "weights").glob("*_s1.pt"))
    net = TG.load_weights(str(w))
    assert abs(float(net.m.refine.sigma()) - json.loads((tmp_path / "lb" / "KSDD" / "results_s1.json").read_text(encoding="utf-8"))[
        name]["learned blur sigma"]) < 1e-6
    TG.LEARN_BLUR[0] = 0.0                                           # later builds in this process: off again


def test_mask_shapes_and_switch(tmp_path, monkeypatch):
    Y = torch.zeros(2, 80, 80, dtype=torch.uint8)
    yy, xx = torch.meshgrid(torch.arange(80), torch.arange(80), indexing="ij")
    Y[0][((yy - 40) ** 2 + (xx - 40) ** 2) <= 15 ** 2] = 1          # a disk of diameter about 31
    Y[1, 10:13, 5:75] = 1                                            # a thin line, 3 x 70
    W, Q = TG.mask_shapes(Y)
    assert len(W) == 2 and 29 <= W[0] <= 33 and Q[0] > 0.8           # large and compact
    assert W[1] <= 4 and Q[1] < 0.2                                  # thin and elongated
    sets = make_sets(tmp_path)
    p = TG.build_parser()
    for mode, extra in (("auto", ["--seg-split", "5"]), ("auto", []), ("on", ["--seg-split", "5"]), ("off", [])):
        a = TG.finish_args(p.parse_args(TG.expand_presets(FROZEN + ["--sets", str(sets / "fold0"), "--out", "x",
                                                                     "--smooth-map", mode, "--fraction", "0.05"] + extra)))
        note = TG.decide_smooth(a, sets / "fold0", ["KSDD"])
        if mode == "off":
            assert note == "" and a.learn_blur == 0
        elif mode == "on":
            assert a.learn_blur == TG.SMOOTH_MAX_BOUND and "on" in note
        elif extra:                                                  # the fake defects: small blobs
            assert "masked regions" in note and (a.learn_blur == 0 or a.learn_blur <= TG.SMOOTH_MAX_BOUND)
        else:                                                        # 5% labels without a split: not known here
            assert "no pixel masks" in note and a.learn_blur == 0
    TG.LEARN_BLUR[0] = 0.0


def fake(folder: Path, seed: int, v: float, sigma=None):
    folder.mkdir(parents=True, exist_ok=True)
    r = {"validation AUPRC": v} | ({"learned blur sigma": sigma} if sigma is not None else {})
    (folder / f"results_s{seed}.json").write_text(json.dumps({"chance": 0.1, "GN-RX x": r}))
