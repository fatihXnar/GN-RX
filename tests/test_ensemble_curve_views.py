import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_curve as EC  # noqa: E402
import train_gnrx as TG  # noqa: E402


class _Net:
    def n_parameters(self):
        return 7


def test_model_maps_views(tmp_path, monkeypatch):
    p = tmp_path / "m.pt"
    torch.save({"kind": "gnrx"}, p)
    pos = torch.linspace(0, 1, 5).view(1, 1, 5)
    monkeypatch.setattr(TG, "load_weights", lambda path, device: _Net())
    monkeypatch.setattr(EC, "logit_maps", lambda net, X, device: X.mean(1) + pos)
    X = torch.rand(2, 3, 4, 5)
    m1, k = EC.model_maps(str(p), X, "cpu")
    m4, _ = EC.model_maps(str(p), X, "cpu", views=4)
    assert k == 7
    assert torch.allclose(m1, X.mean(1) + pos)
    assert torch.allclose(m4, X.mean(1) + 0.5)              # the ramp and its mirror average to 0.5
