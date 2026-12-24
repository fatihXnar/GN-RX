import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import flip_select as FS  # noqa: E402


def test_views_flip_back_and_average():
    X = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
    eq = FS.view_maps(lambda x: x.mean(1), X, 4)                 # flip-equivariant: every view the same
    assert all(torch.allclose(eq[k], X.mean(1)) for k in (1, 2, 4))
    pos = torch.linspace(0, 1, 5).view(1, 1, 5)
    f = lambda x: x.mean(1) + pos                                # not equivariant: a fixed left-right ramp
    m = FS.view_maps(f, X, 4)
    assert torch.allclose(m[1], X.mean(1) + pos)
    assert torch.allclose(m[2], X.mean(1) + 0.5)                 # the ramp and its mirror average to 0.5
    assert torch.allclose(m[4], X.mean(1) + 0.5)


def test_decide_rule():
    r = lambda p, i: {"pixel AUPRC": p, "image AP": i}
    res = {"0": {1: [r(0.50, 0.90)], 2: [r(0.51, 0.90)], 4: [r(0.52, 0.90)]},
           "53": {1: [r(0.70, 0.92)], 2: [r(0.70, 0.92)], 4: [r(0.71, 0.92)]}}
    ok, info = FS.decide(res, 0.005, 0.01)
    assert ok and abs(info["mean difference"] - 0.015) < 1e-9
    res["53"][4] = [r(0.71, 0.90)]                               # image AP -0.02 in one group
    assert not FS.decide(res, 0.005, 0.01)[0]
