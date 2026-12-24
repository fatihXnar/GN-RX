"""Campaign 5b: eval_mvtec_metrics.py reads GN-RX models (train_gnrx.py --save-weights)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_gnrx as TG            # noqa: E402
import eval_mvtec_metrics as EM    # noqa: E402
from test_gnrx import toy          # noqa: E402


def test_metrics_script_loads_and_scores_gnrx(tmp_path, monkeypatch):
    X, Y, K = toy(n=16)
    d = tmp_path / "sets" / "carpet"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "carpet",
                                      "--seeds", "0", "--steps", "4", "--fraction", "0.5", "--final", "--refine",
                                      "headg", "--threads", "1", "--save-weights", "--out", str(tmp_path / "runs" / "gnrx")])
    TG.main()
    s, r = EM.maps_for("GN-RX, sim. anomalies", tmp_path / "runs", "carpet", 0, tmp_path / "sets", "cpu")
    assert s is not None and s.shape == (16, 32, 32) and torch.isfinite(s).all()
    assert r is not None and abs(EM.auprc(s, Y.bool()) - r["AUPRC"]) < 1e-4    # the same maps as in training
    s2, r2 = EM.maps_for("GN-RX, sim. anomalies", tmp_path / "runs", "carpet", 1, tmp_path / "sets", "cpu")
    assert s2 is None and r2 is None                                              # no such model: skipped


def test_metrics_script_reads_draem_700_epochs(tmp_path, monkeypatch):
    """24 Nov: DRAEM trained with --draem-epochs 700 is stored as "Baseline: DRAEM 700ep 0%"; --models selects it."""
    import json
    X, Y, K = toy(n=4)
    d = tmp_path / "sets" / "carpet"
    d.mkdir(parents=True)
    torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / "test.pt")
    w = tmp_path / "runs" / "zero" / "carpet" / "weights" / "w.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"")
    (w.parents[1] / "results_s0.json").write_text(json.dumps({"Baseline: DRAEM 700ep 0%": {
        "AUPRC": 0.5, "weights": "carpet\\weights\\w.pt"}}))
    rec, dis = torch.nn.Identity(), torch.nn.Conv2d(6, 2, 1)
    monkeypatch.setattr(EM, "load_model", lambda path, dev: {"rec": rec, "dis": dis})
    s, r = EM.maps_for("DRAEM, 700 epochs", tmp_path / "runs", "carpet", 0, tmp_path / "sets", "cpu")
    assert s is not None and s.shape == (4, 32, 32) and r["AUPRC"] == 0.5
    assert EM.maps_for("DRAEM", tmp_path / "runs", "carpet", 0, tmp_path / "sets", "cpu") == (None, None)
    monkeypatch.setattr(sys, "argv", ["eval_mvtec_metrics.py", "--models", "nope"])
    with pytest.raises(SystemExit):                                               # unknown model names are refused
        EM.main()
