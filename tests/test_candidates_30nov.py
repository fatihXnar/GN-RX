"""Untested candidates of 30 Nov: --sa-krx (krx_allowed), --sa-self, --pseudo (apply_pseudo, make_pseudo.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import toy   # noqa: E402
from test_improve_22nov import fake_bank   # noqa: E402


def test_krx_allowed_excludes_the_share_and_the_outlier():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)
    x[0, :, 5:8, 5:8] = 6.0                                       # an outlier blob in image 0
    ok = TG.krx_allowed(x, 0.05)
    assert ok.shape == (2, 32, 32) and ok.dtype == torch.bool
    share = 1 - ok.float().mean((1, 2))
    assert torch.all((share > 0.03) & (share < 0.07))
    assert not ok[0, 5:8, 5:8].any()                               # the blob is not allowed
    v = torch.ones(2, 32, 32, dtype=torch.bool)
    v[:, :, 24:] = False                                           # padded columns: never in the excluded share
    ok2 = TG.krx_allowed(x, 0.05, v)
    assert ok2[:, :, 24:].all()
    assert torch.equal(TG.krx_allowed(x, 0.05), ok)                 # fixed features: deterministic


def _sets(tmp_path):
    X, Y, K = toy(n=16)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    return tmp_path / "sets"


@pytest.mark.parametrize("opt,tag", [("--sa-krx", "sakrx0.05"), ("--sa-self", "saself0.5")])
def test_sa_options_end_to_end(tmp_path, monkeypatch, opt, tag):
    sets = _sets(tmp_path)
    import train_packed as TP
    monkeypatch.setattr(TP, "make_bank", lambda dtd, size, **k: fake_bank(size))
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    val = "0.05" if opt == "--sa-krx" else "0.5"
    common = ["train_gnrx.py", "--sets", str(sets), "--materials", "T", "--seeds", "0", "--steps", "6", "--sa",
              "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1", "--img-topk", "16", "--pack", "2",
              "--save-weights"]
    W = {}
    for out, extra in (("ref", []), ("new", [opt, val])):
        monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / out)] + extra)
        TG.main()
        W[out] = torch.load(next((tmp_path / out / "T" / "weights").glob("*.pt")), weights_only=False)["state"]
    r = json.loads((tmp_path / "new" / "T" / "results_s0.json").read_text(encoding="utf-8"))
    assert any(tag in k for k in r)
    assert any(not torch.equal(W["ref"][k], W["new"][k]) for k in W["ref"] if W["ref"][k].is_floating_point())
    monkeypatch.setattr(sys, "argv", [c for c in common if c != "--sa"] + ["--fraction", "0.5", "--out",
                                                                          str(tmp_path / "bad"), opt, val])
    with pytest.raises(SystemExit):
        TG.main()


def test_apply_pseudo(tmp_path):
    Y = torch.zeros(6, 4, 4, dtype=torch.uint8)
    Y[:4, 0, 0] = 1                                                # images 0-3 defective
    lab = torch.tensor([1, 0, 0, 0, 1, 1], dtype=torch.bool)       # image 0 masked; 4, 5 defect-free
    M = torch.zeros(3, 4, 4, dtype=torch.bool)
    M[0, 1:3, 1:3] = True                                          # image 1: a pseudo-mask; image 2: empty
    M[2, 2, 2] = True                                              # image 0 (masked): ignored
    p = tmp_path / "ps.pt"
    torch.save({"index": torch.tensor([1, 2, 0]), "masks": M}, p)
    Z, lab2, k = TG.apply_pseudo(Y, lab, str(p))
    assert k == 1 and lab2.tolist() == [True, True, False, False, True, True]
    assert Z[1].sum() == 4 and Z[1, 0, 0] == 0 and torch.equal(Z[2], Y[2]) and torch.equal(Z[0], Y[0])
    torch.save({"index": torch.tensor([1]), "masks": torch.zeros(1, 5, 5, dtype=torch.bool)}, p)
    with pytest.raises(SystemExit):
        TG.apply_pseudo(Y, lab, str(p))
