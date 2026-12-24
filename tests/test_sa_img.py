"""--sa-img (30 Nov, screen 2): with --sa and --pack every image of the batch enters the detection loss (half with a
simulated anomaly, half clean) plus an image loss; it changes the model, names its results, and needs --sa."""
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


def test_sa_img_end_to_end_packed(tmp_path, monkeypatch):
    X, Y, K = toy(n=16)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    import train_packed as TP
    monkeypatch.setattr(TP, "make_bank", lambda dtd, size, **k: fake_bank(size))
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    common = ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "T", "--seeds", "0", "--steps", "6",
              "--sa", "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1", "--img-topk", "16",
              "--pack", "2", "--save-weights"]
    res, W = {}, {}
    for out, extra in (("ref", []), ("img", ["--sa-img", "1.0"])):
        monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / out)] + extra)
        TG.main()
        res[out] = json.loads((tmp_path / out / "T" / "results_s0.json").read_text(encoding="utf-8"))
        W[out] = torch.load(next((tmp_path / out / "T" / "weights").glob("*.pt")), weights_only=False)["state"]
    assert any("saimg1" in k for k in res["img"]) and not any("saimg" in k for k in res["ref"])
    assert any(not torch.equal(W["ref"][k], W["img"][k]) for k in W["ref"] if W["ref"][k].is_floating_point())
    monkeypatch.setattr(sys, "argv", common[:9] + ["--fraction", "0.5"] + common[10:]
                        + ["--out", str(tmp_path / "bad"), "--sa-img", "1.0"])
    with pytest.raises(SystemExit):
        TG.main()
