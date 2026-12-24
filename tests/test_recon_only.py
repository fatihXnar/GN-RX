"""--recon-only: 0% labels without simulated anomalies. Only the
encoder and its projections learn; the head, the refinement and the scalars keep their start values, no training
label is read, and the other zero-label and label options are refused."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import toy   # noqa: E402


def write_sets(root, zero_labels=False):
    X, Y, K = toy(n=16)
    d = root / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        Ys = torch.zeros_like(Y) if zero_labels and split == "train" else Y
        torch.save({"X": X, "Y": Ys, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    return root


def run(monkeypatch, sets, out, extra):
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--sets", str(sets), "--materials", "T", "--seeds", "0",
                                      "--steps", "6", "--frozen", "--threads", "1", "--save-weights",
                                      "--out", str(out)] + extra)
    TG.main()
    r = json.loads((out / "T" / "results_s0.json").read_text(encoding="utf-8"))
    name = next(k for k in r if k != "chance")
    return name, torch.load(next((out / "T").rglob("*.pt")), weights_only=False)["state"]


@pytest.mark.parametrize("pack", [["--pack", "8"], []])
def test_recon_only_trains_the_encoder_only(tmp_path, monkeypatch, pack):
    name, w = run(monkeypatch, write_sets(tmp_path / "a"), tmp_path / "o1", ["--recon-only"] + pack)
    assert "reconstruction only" in name and name.endswith(" 0%") and "pyr" not in name
    start = {"m.a0": 0.0, "m.t": math.log(4.0)}
    for k, v in w.items():
        if not v.is_floating_point():
            continue
        if k in start:                                   # the scalars keep their start values
            assert float(v) == pytest.approx(start[k], abs=1e-7), k
        elif "head" in k:                                # the head has no gradient
            assert float(v.abs().max()) == 0.0, k
    moved = [k for k, v in w.items() if "proj" in k and v.is_floating_point() and float(v.abs().max()) > 0]
    assert moved, sorted(w)                              # the projections left zero: the features are trained
    # the labels of the training crops are not read: the same model with all of them set to zero
    name0, w0 = run(monkeypatch, write_sets(tmp_path / "b", zero_labels=True), tmp_path / "o2", ["--recon-only"] + pack)
    assert name0 == name and all(torch.equal(w[k], w0[k]) for k in w)


@pytest.mark.parametrize("extra", [["--fraction", "0.5"], ["--sa"], ["--lam-r", "0"], ["--seen-kinds", "1"]])
def test_recon_only_refuses_labels_and_simulated_anomalies(tmp_path, monkeypatch, extra):
    with pytest.raises(SystemExit):
        run(monkeypatch, write_sets(tmp_path / "a"), tmp_path / "o", ["--recon-only", "--pack", "8"] + extra)


def test_recon_clean_uses_the_clean_crops_only(tmp_path, monkeypatch):
    """--recon-clean (24 Nov): the reconstruction alone on the crops without anomalies; its own result name; refused
    without --recon-only. The clean crops of the toy set are the odd ones, so the model differs from --recon-only."""
    sets = write_sets(tmp_path / "a")
    n_all, w_all = run(monkeypatch, sets, tmp_path / "o1", ["--recon-only", "--pack", "8"])
    n_cl, w_cl = run(monkeypatch, sets, tmp_path / "o2", ["--recon-only", "--recon-clean", "--pack", "8"])
    assert n_cl == n_all.replace(" 6 steps", " clean 6 steps") and n_cl != n_all
    assert any(not torch.equal(w_all[k], w_cl[k]) for k in w_all if w_all[k].is_floating_point())
    import train_gnrx as TG_
    d = TG_.load_material(type("A", (), {"sa": False, "recon_clean": True, "recon_only": True, "shift_val": None})(),
                          sets, "T")
    assert int(d["train"][1].sum()) == 0 and len(d["train"][0]) == 8
    with pytest.raises(SystemExit):
        run(monkeypatch, sets, tmp_path / "o3", ["--recon-clean", "--fraction", "0.5", "--pack", "8"])
