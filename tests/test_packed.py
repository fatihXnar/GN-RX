"""Packed training gives the same models as the separate training scripts.

The test runs in float64, where the two must agree to about 1e-12 if they compute the same thing (same
initialization, batches, masks, reference statistics, clipping, and Adam steps). In float32, rounding differences
grow during training to about 1e-3 to 1e-2 relative in the weights, the same size as between two separate runs with
1 and 2 CPU threads. Needs the mixed_v2 crops of Asphalt and Wood (set GNRX_SETS to the set folder).
  python -m pytest tests/test_packed.py -q
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import pytest
import torch

from gnrx.data.textures import load_set
import train_gnrx_base as TC
import train_gnrx_ae as AE
import train_fair as TF
import train_packed as TP

# the crop sets: GNRX_SETS, or the earlier cache, or the sets the suite builds (../Data/Suite/syn64)
SETS = next((p for p in ([Path(os.environ["GNRX_SETS"])] if os.environ.get("GNRX_SETS") else
                         [ROOT.parent / "Data/Synthetic/Cache/mixed_v2", ROOT.parent / "Data/Suite/syn64"])
             if (p / "Asphalt" / "train.pt").exists()), ROOT.parent / "Data/Synthetic/Cache/mixed_v2")
MATS = ["Asphalt", "Wood"]
STEPS = 10
TOL = 1e-9
SPECS = [("Asphalt", 0), ("Wood", 0), ("Asphalt", 1)]
pytestmark = pytest.mark.skipif(not all((SETS / m / "train.pt").exists() for m in MATS), reason="no data")


@pytest.fixture(autouse=True)
def float64(monkeypatch):
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda self, *a, **k: self.double())   # the scripts call Y.float()
    yield
    torch.set_default_dtype(torch.float32)


def data():
    return {m: tuple(t.double() if i == 0 else t for i, t in enumerate(load_set(SETS / m, "Train")[:2])) for m in MATS}


def worst(m_sep, m_pack):
    s, p = m_sep.state_dict(), m_pack.state_dict()
    return max(float((p[k] - s[k]).abs().max() / s[k].abs().max().clamp(min=1e-12))
               for k in s if s[k].is_floating_point())


@pytest.mark.parametrize("frac", [0.05, 1.0])
def test_base(frac):
    d = data(); pool = TP.Pool(d, "cpu")
    specs = [(m, s, frac) for m, s in SPECS]
    packed, _, _, _ = TP.train_base_packed(pool, specs, STEPS, "cpu", False)
    for (m, s, _), mp in zip(specs, packed):
        ms, _ = TC.train(*d[m], frac, STEPS, s, "cpu", levels=3)
        assert worst(ms, mp) < TOL


@pytest.mark.parametrize("kind", ["PW", "UN"])
def test_fair(kind):
    d = data(); pool = TP.Pool(d, "cpu")
    specs = [(m, s, 0.1) for m, s in SPECS]
    packed = TP.train_fair_packed(pool, kind, specs, STEPS, "cpu")
    for (m, s, _), mp in zip(specs, packed):
        ms, _, _ = TF.train(kind, *d[m], 0.1, STEPS, s, "cpu")
        assert worst(ms, mp) < TOL


def test_mae_and_pretraining():
    d = data(); pool = TP.Pool(d, "cpu")
    zero = [(m, s, 0.0) for m, s in SPECS]
    packed, hist, lp0, lp1 = TP.train_base_packed(pool, zero, STEPS, "cpu", True, 1.0, 16, 0.6)
    fine = [(m, s, 0.05) for m, s in SPECS]
    packed2, _, _, _ = TP.train_base_packed(pool, fine, STEPS, "cpu", True, 0.0, 16, 0.6, inits=packed)
    for g, (m, s, _) in enumerate(zero):
        ms, hs, a0, a1 = AE.train(d[m][0], STEPS, s, "cpu", 1.0, 0.0, patch=16, ratio=0.6)
        assert worst(ms, packed[g]) < TOL
        assert abs(hs[0][0] - hist[g][0][0]) < 1e-6 and abs(a1 - lp1[g]) < 1e-9
        ms2, _, _, _ = AE.train(d[m][0], STEPS, s, "cpu", 0.0, 0.0, patch=16, ratio=0.6, Y=d[m][1], fraction=0.05,
                                init=ms)
        assert worst(ms2, packed2[g]) < TOL
        assert abs(float(ms2.t) - float(ms.t)) > 1e-4             # the fine-tuning steps did update the model
