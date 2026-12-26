"""--epochs: the training length in epochs, converted to steps per training set; with --mixed the
balanced epoch of Bozic et al. and SuperSimpleNet."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_gnrx as TG     # noqa: E402
from test_gnrx import args, toy   # noqa: E402


def test_epoch_images_and_steps():
    X, Y, K = toy(n=24)                                  # 12 crops with an anomaly, 12 without
    a = args(batch=8, epochs=80.0, mixed=False)
    assert TG.epoch_images(a, X, Y) == 24
    assert TG.with_epochs(a, X, Y).steps == 240          # 80 x 24 / 8
    a.mixed = True
    assert TG.epoch_images(a, X, Y) == 24                # twice the 12 defect images
    Y2 = Y.clone()
    Y2[2::4] = 0                                         # 6 defect images left
    assert TG.epoch_images(a, X, Y2) == 12
    assert TG.with_epochs(a, X, Y2).steps == 120
    assert a.steps == 6                                  # the options themselves are not changed


def test_the_paper_settings_in_epochs():
    """6000 steps of 8 on 600 synthetic crops are 80 epochs; on KolektorSDD2 (246 defect images) 100 balanced
    epochs are 6150 steps."""
    a = args(batch=8, epochs=80.0, mixed=False)
    X = torch.zeros(600, 1, 1, 1)
    assert TG.with_epochs(a, X, torch.zeros(600, 1, 1)).steps == 6000
    Y = torch.zeros(2331, 1, 1)
    Y[:246] = 1
    a = args(batch=8, epochs=100.0, mixed=True)
    assert TG.with_epochs(a, torch.zeros(2331, 1, 1, 1), Y).steps == 6150


def test_without_epochs_nothing_changes_and_the_name_says_epochs():
    X, Y, K = toy(n=8)
    a = args(steps=6000, epochs=0.0)
    assert TG.with_epochs(a, X, Y) is a
    a.model, a.head_mode = "gnrx", "center"
    assert "6000 steps" in TG.result_name(a)
    a.epochs = 80.0
    n = TG.result_name(a)
    assert "80 epochs" in n and "steps" not in n


def test_parser_has_epochs():
    a = TG.build_parser().parse_args(["--sets", "s", "--out", "o", "--epochs", "100"])
    assert a.epochs == 100.0 and a.steps == 3000


def test_epochs_end_to_end_packed_and_unpacked(tmp_path, monkeypatch):
    """Two materials of different sizes: each model trains its own number of steps, on both paths, and the pack of
    one material holds only models with the same steps."""
    import json
    for m, n in (("T", 16), ("U", 8)):
        X, Y, K = toy(n=n)
        d = tmp_path / "sets" / m
        d.mkdir(parents=True)
        for split in ("train", "validation", "test"):
            torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    common = ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "T", "U", "--seeds", "0", "1",
              "--epochs", "2", "--fraction", "0.5", "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1"]
    for out, extra in (("p", ["--pack", "8"]), ("s", [])):
        monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / out)] + extra)
        TG.main()
        for m, steps in (("T", 4), ("U", 2)):            # 2 epochs x 16 / 8 and 2 x 8 / 8
            for sd in (0, 1):
                r = json.loads((tmp_path / out / m / f"results_s{sd}.json").read_text(encoding="utf-8"))
                name, v = next((k, v) for k, v in r.items() if k != "chance")
                assert v["steps"] == steps and v["epochs"] == 2.0 and "2 epochs" in name


def test_epochs_in_train_packed(tmp_path, monkeypatch):
    """The baselines (PW here) take the same unit: one pass over the training crops, every label fraction the same
    steps."""
    import json
    import train_packed as TP
    X, Y, K = toy(n=16)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    monkeypatch.setenv("GNRX_POOL_CPU", "0")
    monkeypatch.setattr(sys, "argv", ["train_packed.py", "--sets", str(tmp_path / "sets"), "--materials", "T",
                                      "--seeds", "0", "--kind", "PW", "--fraction", "0.25", "--epochs", "3",
                                      "--device", "cpu", "--out", str(tmp_path / "o")])
    TP.main()
    r = json.loads((tmp_path / "o" / "T" / "results_s0.json").read_text(encoding="utf-8"))
    v = next(v for k, v in r.items() if k != "chance")
    assert v["steps"] == 6 and v["epochs"] == 3.0          # 3 x 16 / 8


def test_cost_script_builds_the_frozen_model():
    """gnrx_cost.py --frozen: the model as train_gnrx.py builds it (the refinement included)."""
    import argparse
    import gnrx_cost as GC
    net = GC.make(argparse.Namespace(frozen="--refine headg"), 3, torch.device("cpu"))
    assert net.n_parameters() == 19168
