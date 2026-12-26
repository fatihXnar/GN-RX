"""Saved weights rebuild the same model (gnrx/weights.py). No data needed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import torch

import train_gnrx_base as TC
import train_fair as TF
from gnrx.weights import load_model, save_weights, weight_path


def test_roundtrip(tmp_path):
    x = torch.randn(2, 3, 40, 56)
    torch.manual_seed(0)
    m = TC.GNRXBase(3, 3)
    with torch.no_grad():
        m.update_reference(m.phi(x), torch.ones(2, 40 * 56)); m.b.fill_(2.0)
    m.eval()
    p = save_weights(weight_path(tmp_path, "Asphalt", "CN-RX (3 levels) 10%", 1), "GNRXBase", {"in_channels": 3, "levels": 3},
                     {"model": m})
    assert p.name == "CN-RX_3_levels_10_s1.pt"
    with torch.no_grad():
        assert torch.equal(m(x)[0], load_model(p)(x)[0])
    blob = torch.load(p, weights_only=False)             # files saved before the renaming of 26 Dec 2026 still load
    blob["kind"] = "CN" + "RX"
    torch.save(blob, p)
    with torch.no_grad():
        assert torch.equal(m(x)[0], load_model(p)(x)[0])
    for kind in ("PW", "UN"):
        n = TF.build(kind, 3).eval()
        q = save_weights(tmp_path / f"{kind}.pt", kind, {"in_channels": 3}, {"model": n})
        x8 = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            assert torch.equal(n(x8)[0], load_model(q)(x8)[0])
