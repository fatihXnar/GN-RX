import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import train_gnrx as TG


def nets(m):
    a = TG.build_parser().parse_args("--final --mixed --refine headg --pyramid 3 --dilate --img-topk 256 "
                                     "--sets x --out y".split())
    return [TG.build(1, a, s).eval() for s in range(m)]


def test_ensemble_mean_packed_equals_separate():
    torch.manual_seed(0)
    ns = nets(3)
    with torch.no_grad():                        # distinct models: perturb the heads
        for i, n in enumerate(ns):
            for p in n.parameters():
                p.add_(0.01 * i * torch.randn_like(p))
    X = torch.randn(2, 1, 64, 96)
    ref = torch.stack([n(X) for n in ns]).mean(0)
    e = TG.Ensemble(ns)
    assert e.M == 3 and e.parameter_count() == 3 * ns[0].n_parameters() == 3 * 19024
    assert torch.allclose(e(X), ref, atol=1e-5)
    assert torch.allclose(TG.Ensemble(ns, packed=False)(X), ref, atol=1e-6)
    s, _ = TG.predict(e, X, "cpu")
    assert torch.allclose(s.view(2, -1), ref, atol=1e-5)


def test_ensemble_of_one_is_the_model():
    n = nets(1)
    X = torch.randn(1, 1, 64, 64)
    assert torch.equal(TG.Ensemble(n)(X), n[0](X))
