import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import torch

import ensemble_curve as EC


def test_subsets_all_and_capped():
    assert EC.subsets(5, 2, 252) == [c for c in __import__("itertools").combinations(range(5), 2)]
    s = EC.subsets(10, 5, 20)
    assert len(s) == 20 and len(set(s)) == 20 and s == EC.subsets(10, 5, 20)


def test_curve_mean_of_maps_and_summary():
    maps = [torch.full((2, 3, 3), float(i)) for i in range(3)]
    seen = []

    def scorer(m, T):
        seen.append(m.clone())
        return {"pixel AUPRC": float(m.mean()), "image AP": 1.0}
    c = EC.curve(maps, None, [1, 2, 3], 252, scorer)
    assert [len(c[m]) for m in (1, 2, 3)] == [3, 3, 1]
    assert [r["pixel AUPRC"] for r in c[2]] == [0.5, 1.0, 1.5]
    assert c[3][0]["pixel AUPRC"] == 1.0
    assert all(float(maps[i].mean()) == i for i in range(3))          # the cached maps are not changed
    S = EC.summarize({"-": c})
    assert S[2]["pixel AUPRC"] == {"mean": 1.0, "min": 0.5, "max": 1.5, "subsets": 3}
    S2 = EC.summarize({"a": c, "b": c})
    assert S2[1]["pixel AUPRC"]["min"] == S2[1]["pixel AUPRC"]["max"] == 1.0
    assert "| g | 2 | 38,336 | 3 |" in EC.table({"g": S}, 19168)


def test_model_maps_baseline_and_gnrx(tmp_path):
    import train_fair as TF
    import train_gnrx as TG
    from gnrx.weights import save_weights
    torch.manual_seed(0)
    X = torch.randn(3, 3, 64, 64)
    m = TF.build("PW", 3, 4).eval()
    p = save_weights(tmp_path / "pw.pt", "PW", {"in_channels": 3, "width": 4}, {"model": m}, None)
    s, n = EC.model_maps(str(p), X, "cpu")
    assert s.shape == (3, 64, 64) and n == sum(q.numel() for q in m.parameters())
    assert torch.allclose(s.flatten(1), TF.predict(m, X, "cpu").float().flatten(1))
    a = TG.build_parser().parse_args("--final --mixed --refine headg --pyramid 3 --dilate --img-topk 256 "
                                     "--sets x --out y".split())
    g = TG.build(3, a, 0).eval()
    q = tmp_path / "g.pt"
    torch.save({"kind": "gnrx", "name": "x", "material": "M", "seed": 0, "channels": 3,
                "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, list))},
                "state": {k: v.detach() for k, v in g.state_dict().items()}}, q)
    s2, n2 = EC.model_maps(str(q), X, "cpu")
    assert s2.shape == (3, 64, 64) and n2 == g.n_parameters()


def test_size_label_one_size_and_mixed():
    assert EC.size_label(4, [19168] * 8) == "76,672"
    assert EC.size_label(4, [5000, 5000, 19168, 19168]) == "48,336"
    assert EC.size_label(1, [5000, 19168]) == "mixed"
    S = {"0": {1: {"pixel AUPRC": {"mean": 0.5, "min": 0.4, "max": 0.6, "subsets": 2}},
               2: {"pixel AUPRC": {"mean": 0.6, "min": 0.6, "max": 0.6, "subsets": 1}}}}
    md = EC.table(S, {"0": [5000, 19168]})
    assert "| 0 | 1 | mixed | 2 |" in md and "| 0 | 2 | 24,168 | 1 |" in md
    assert "| 0 | 2 | 38,336 |" in EC.table(S, 19168)
