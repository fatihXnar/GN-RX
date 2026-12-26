"""The speed-up of Nov. 2026 (gnrx/fastmath.py) computes the same CN-RX as before (GNRX_LEGACY=1).

In float64 the fast and the legacy computation must agree to rounding (about 1e-9 relative or better), for the
scores, the gradients and complete packed training runs. Data tests need the 64 x 64 crops (GNRX_SETS, default
../Data/Suite/syn64) and are skipped without them.
  python -m pytest tests/test_fast_exact.py -q
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import pytest
import torch

from gnrx.fastmath import schur_map, spd_inverse
from gnrx.fastmath import chol_inverse
import train_gnrx_base as TC

SETS = Path(os.environ.get("GNRX_SETS", ROOT.parent / "Data/Suite/syn64"))


@pytest.fixture()
def legacy_switch():
    old = TC.LEGACY[0]
    yield TC.LEGACY
    TC.LEGACY[0] = old


def model(dt, width=8, head=True):
    torch.manual_seed(0)
    m = TC.GNRXBase(3, levels=3, res_head=head, width=width, d=8).to(dt)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
        m.b.fill_(0.7)
        if head:
            m.head.weight.normal_(0, 0.1)
        for _ in range(3):
            xx = torch.randn(4, 3, 32, 32, dtype=dt)
            m.update_reference(m.phi(xx), torch.rand(4, 32 * 32, dtype=dt))
    return m


def test_schur_identity():
    torch.manual_seed(1)
    D, c = 27, 3
    Z = torch.randn(500, D, dtype=torch.float64) @ torch.randn(D, D, dtype=torch.float64)
    C = Z.T @ Z / 500 + 1e-3 * torch.eye(D, dtype=torch.float64)
    mu = torch.randn(D, dtype=torch.float64)
    z = torch.randn(100, D, dtype=torch.float64)
    G, g = schur_map(C, mu, c)
    r = z @ G.T + g
    zc = z - mu
    diff = ((zc @ chol_inverse(C)) * zc).sum(-1) - ((zc[:, :c] @ chol_inverse(C[:c, :c])) * zc[:, :c]).sum(-1)
    assert torch.allclose((r * r).sum(-1), diff, rtol=1e-9, atol=1e-9)
    assert torch.allclose(spd_inverse(C[:c, :c]), torch.linalg.inv(C[:c, :c]), rtol=1e-10)
    assert torch.allclose(spd_inverse(C), torch.linalg.inv(C), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("width,head", [(8, True), (16, False)])
def test_model_fast_equals_legacy(legacy_switch, width, head):
    dt = torch.float64
    m = model(dt, width, head)
    x = torch.randn(2, 3, 48, 48, dtype=dt)
    out = {}
    for leg in (True, False):
        legacy_switch[0] = leg
        m.eval()
        with torch.no_grad():
            ev = m(x)
        m.train(); m.zero_grad()
        tr = m(x)
        tr[0].pow(2).sum().backward()
        grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        out[leg] = (ev, tr, grads)
    for a, b in zip(out[True][0] + out[True][1], out[False][0] + out[False][1]):
        assert torch.allclose(a, b, rtol=1e-8, atol=1e-8)
    for n, ga in out[True][2].items():
        gb = out[False][2][n]
        if re.fullmatch(r"blocks\.\d+\.[03]\.bias", n):
            continue                                # biases before GroupNorm: true gradient 0, only rounding noise
        assert float((ga - gb).abs().max() / ga.abs().max().clamp(min=1e-30)) < 1e-7, n


def test_eval_keeps_no_features():
    m = model(torch.float32).eval()
    with torch.no_grad():
        m(torch.randn(1, 3, 32, 32))
    assert m.last_phi is None


@pytest.mark.skipif(not (SETS / "Asphalt" / "train.pt").exists(), reason="no data")
@pytest.mark.parametrize("kind", ["base", "mae_robust"])
def test_packed_training_fast_equals_legacy(legacy_switch, monkeypatch, kind):
    import train_packed as TP
    from gnrx.data.textures import load_set
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())
    try:
        d = {m: tuple(t.double() if i == 0 else t for i, t in enumerate(load_set(SETS / m, "Train")[:2]))
             for m in ("Asphalt",)}
        specs = [("Asphalt", 0, 0.05 if kind == "base" else 0.0)]
        res = {}
        for leg in (True, False):
            legacy_switch[0] = leg
            pool = TP.Pool(d, "cpu")
            if kind == "base":
                ms, *_ = TP.train_base_packed(pool, specs, 8, "cpu", False, res_head=True)
            else:
                ms, *_ = TP.train_base_packed(pool, specs, 8, "cpu", True, 1.0, 16, 0.6, robust=2.0)
            res[leg] = ms[0].state_dict()
        for k, v in res[True].items():
            if v.is_floating_point():
                rel = float((v - res[False][k]).abs().max() / v.abs().max().clamp(min=1e-12))
                assert rel < 1e-7, (k, rel)
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.skipif(not (SETS / "Asphalt" / "train.pt").exists(), reason="no data")
@pytest.mark.parametrize("kind", ["base", "mae_robust"])
def test_step_graph_logic_equals_eager(kind):
    """The CUDA-graph runner of train_packed (warm-up, check from a saved state, fixed input buffers, replay) with
    an eager stand-in for the graph (CPU): the trained models equal plain eager training exactly."""
    import train_packed as TP
    from gnrx.data.textures import load_set
    d = {m: load_set(SETS / m, "Train")[:2] for m in ("Asphalt",)}
    specs = [("Asphalt", 0, 0.05 if kind == "base" else 0.0), ("Asphalt", 1, 0.05 if kind == "base" else 0.0)]
    res = {}
    for test in (False, True):
        TP.GRAPH_TEST[0] = test
        try:
            pool = TP.Pool(d, "cpu")
            if kind == "base":
                ms, *_ = TP.train_base_packed(pool, specs, 9, "cpu", False, res_head=True)
            else:
                ms, *_ = TP.train_base_packed(pool, specs, 9, "cpu", True, 1.0, 16, 0.6, robust=2.0)
        finally:
            TP.GRAPH_TEST[0] = False
        res[test] = [m.state_dict() for m in ms]
    for a, b in zip(res[False], res[True]):
        for k, v in a.items():
            assert torch.equal(v, b[k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.skipif(not (SETS / "Asphalt" / "train.pt").exists(), reason="no data")
def test_cuda_graph_training_close_to_eager():
    """On a GPU: packed CN-RX training with the CUDA graph is used (not the eager fallback) and gives the same
    models as eager training up to rounding (scores of the trained models on held-out crops)."""
    import train_packed as TP
    from gnrx.data.textures import load_set
    d = {m: load_set(SETS / m, "Train")[:2] for m in ("Asphalt",)}
    Xv = load_set(SETS / "Asphalt", "Validation")[0][:16].cuda()
    specs = [("Asphalt", s, 0.05) for s in range(4)]
    out = {}
    for g in (False, True):
        TP.GRAPH[0] = g
        try:
            pool = TP.Pool(d, "cuda")
            ms, *_ = TP.train_base_packed(pool, specs, 60, "cuda", False, res_head=True)
        finally:
            TP.GRAPH[0] = True
        with torch.no_grad():
            out[g] = torch.stack([m(Xv)[0] for m in ms])
    assert TP.LAST_STEP_MODE[0] == "graph"
    err = float((out[True] - out[False]).abs().max() / out[False].abs().max())
    assert err < 1e-2, err


@pytest.mark.parametrize("width,head,dilate", [(8, True, False), (18, True, True), (16, False, False)])
def test_fold_and_layout_equal(width, head, dilate):
    """The merged inference maps (FOLD) and the channels-last layout (CL) give the same scores (float64)."""
    dt = torch.float64
    torch.manual_seed(0)
    m = TC.GNRXBase(3, levels=3, res_head=head, width=width, d=8, dilate=dilate).to(dt)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
        m.b.fill_(0.7)
        m.update_reference(m.phi(torch.randn(2, 3, 40, 40, dtype=dt)), torch.rand(2, 1600, dtype=dt))
    m.eval()
    x = torch.randn(2, 3, 67, 53, dtype=dt)              # sides not divisible by 4
    old = (TC.FOLD[0], TC.CL[0])
    out = {}
    try:
        for fold in (False, True):
            for cl in (False, True):
                TC.FOLD[0], TC.CL[0] = fold, cl
                with torch.no_grad():
                    out[fold, cl] = m(x)
    finally:
        TC.FOLD[0], TC.CL[0] = old
    for k, v in out.items():
        for a, b in zip(out[False, False], v):
            assert torch.allclose(a, b, rtol=1e-10, atol=1e-10), k
